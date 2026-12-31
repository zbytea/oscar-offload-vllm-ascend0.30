"""Independent release comparison, plus CPU replay of the actual Q1/Q4 bodies."""
import re
import shutil
import subprocess

import pytest

from tools import explore_decode, generate_official_attention as gen, official_decode_release

RELEASE = official_decode_release.transform(gen.decode())
SERVING = (gen.ROOT / "csrc/kernels/attention_cv_official_decode.cpp").read_text()


def method(source, name):
    return source[slice(*gen.function_bounds(source, name))]


@pytest.mark.parametrize("group", explore_decode.GROUPS)
def test_decode_edits_are_independently_reversible(group):
    changed = explore_decode.transform(RELEASE, groups=[group])
    assert changed != RELEASE
    assert explore_decode.transform(changed, groups=[group], reverse=True) == RELEASE
    with pytest.raises(ValueError, match="anchor drift"):
        explore_decode.transform(changed, groups=[group])


def test_v_prefetch_ownership_and_numerical_contract():
    assert explore_decode.transform(RELEASE) == SERVING
    for name in ("LoadPackedInto", "Softmax", "PublishRows", "PublishStatus",
                 "PipelineConsumePv", "CommitPrefetchErrors", "Unpack", "PipelineUnpack"):
        assert method(RELEASE, name) == method(SERVING, name)
    # Preserve the complete flag protocol, including counts and pipe IDs.
    flags = r"CrossCore(?:Wait|Set)Flag[^;]+;"
    assert re.findall(flags, RELEASE) == re.findall(flags, SERVING)
    for name, ready, wait in (
        ("HistoryCubeTask", "(kScoreReady)", "(kPReady)"),
        ("CubeTask", "(kCubeReady)", "(kVectorReady)"),
    ):
        cube = method(SERVING, name)
        send = cube.index(ready)
        assert send < cube.index("LoadResidentB(vOffset") < cube.index(wait, send)
        assert cube.index(wait, send) < cube.index("MatmulResidentB(pOffset")
    upload = method(SERVING, "LoadResidentB")
    assert upload.index("MTE1_MTE2") < upload.index("DataCopy(") < upload.index("MTE2_MTE1")
    assert "256" in upload
    assert "if(liveKvRows)PipelineUnpack" in method(SERVING, "PrefetchKeys")
    assert "if(liveKvRows)PipelineUnpack" in method(SERVING, "PrefetchValues")


def test_host_decode_readers_and_dma(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires C++ compiler")

    def methods(source):
        body = "\n".join(method(source, name) for name in (
            "LoadQueries", "LoadWindowRuns", "LoadPrecise", "PublishKv",
            "ClearPaddedScores", "PipelinePublishKv"))
        for name in ("LogicalPosition", "TailColumns"):
            start = source.index("  __aicore__ int", source.index(" " + name + "(") - 30)
            body += "\n" + source[start:source.index("\n  }", start)+4]
        return body

    # Use identical BF16 bit patterns and FP32 predicates on both paths. This
    # checks offsets, actual copies, live row bounds and error ordering, not
    # device timing or an emulation of the hardware reduction tree.
    harness = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#define __aicore__
using bfloat16_t=uint16_t;
enum class HardEvent { S_V,S_MTE2,V_MTE2,MTE2_V,V_S,V_MTE3,MTE3_MTE2,MTE3_V,MTE2_S };
template<HardEvent> void Fence() {}
constexpr int PIPE_V=0;
template<int> void PipeBarrier() {}
enum class RoundMode { CAST_NONE };
struct DataCopyExtParams { uint32_t rows, bytes, stride, pad, flags; };
template<class T> struct DataCopyPadExtParams { bool pad; int a,b,c; };
int64_t Min64(int64_t a,int64_t b){return std::min(a,b);}
int64_t Max64(int64_t a,int64_t b){return std::max(a,b);}
bool Finite(float x){return std::isfinite(x);}
template<class T> struct Tensor {
  T *p; int n;
  Tensor operator[](int i) const { assert(i>=0 && i<n); return {p+i,n-i}; }
  T GetValue(int i) const { assert(i>=0 && i<n); return p[i]; }
  template<class U> Tensor<U> ReinterpretCast() const {
    return {reinterpret_cast<U*>(p),int(n*sizeof(T)/sizeof(U))};
  }
};
struct Buffer {
  std::vector<uint64_t> data;
  Buffer(int bytes):data(bytes/8,~0ULL){}
  template<class T> Tensor<T> Get(int n=0) {
    int size=int(data.size()*8/sizeof(T));assert(n<=size);
    return {reinterpret_cast<T*>(data.data()),n?n:size};
  }
};
template<class T> void Duplicate(Tensor<T> x,T v,int n){
  assert(n>0 && n<=x.n);std::fill_n(x.p,n,v);
}
void Cast(Tensor<float> dst, Tensor<uint16_t> src,RoundMode,int n) {
  assert(n>0 && n<=dst.n && n<=src.n);
  for(int i=0;i<n;++i){uint32_t u=uint32_t(src.p[i])<<16; std::memcpy(dst.p+i,&u,4);}
}
namespace oscar_bf16 {
void CastRne(Tensor<uint16_t> dst,Tensor<float> src,int n) {
  assert(n>0 && n<=src.n && n<=dst.n);
  for(int i=0;i<n;++i){uint32_t u; std::memcpy(&u,src.p+i,4); dst.p[i]=u>>16;}
}
}
void ReduceSum(Tensor<float> dst,Tensor<float> src,Tensor<float>,int n){
  float s=0; for(int i=0;i<n;++i)s+=src.GetValue(i); dst.p[0]=s;
}
int certs=0;
namespace oscar_official_finite {
bool FiniteRows256(Tensor<float> dst,Tensor<float> src,Tensor<float> scratch,int rows) {
  ++certs; assert(rows>0 && rows<=32 && rows*256<=scratch.n);
  std::fill_n(scratch.p,rows*256,-101.f); // scratch may clobber dead staging only
  bool ok=true;
  for(int r=0;r<rows;++r) {
    ReduceSum(dst,src[r*256],dst[16],256);
    if(!Finite(dst.GetValue(0)))ok=false;
  }
  return ok;
}
}
struct Reader {
  static constexpr int D=256, kHalfKv=64, kElements=kHalfKv*D, kLaneRows=16,
    kHalfRows=16, kKvRows=256, kRowBlocks=1;
  struct {int64_t hk=1,hq=6,recent=256,sink=64,speculative=3,blockTokens=512,
    tagStride=323,windowStride=323*D*2,tokens=320;}g;
  int lane=0,kind=0,error=0,liveKvRows=0,failColumn=-1;
  int64_t qcount=4,qbegin=3,context=700,kvhead=0,kvend=0,requestBegin=3;
  int64_t qOffset=0,scoreOffset=0,kOffset=0,vOffset=kKvRows*D/2;
  Buffer dequantBuf{kElements*4},naturalBuf{kHalfKv*(D+16)*2},packedBuf{kHalfKv*160},
    scratchBuf{kHalfKv*8*4},qFloatBuf{D*4},qBf16Buf{D*2},scoreBuf{kHalfRows*kKvRows*4},
    addressBuf{128};
  std::vector<int64_t> wt;
  std::vector<uint16_t> wk,wv,ck,cv,q,qr,operands;
  std::vector<float> work;
  std::vector<int> reads;
  int queryCopies=0;
  Reader():wt(4*g.tagStride,-1),wk(4*g.windowStride,0x3f80),wv(wk.size(),0x4000),
    ck(g.tokens*2*D,0x4080),cv(ck.size(),0x4100),q(8*16*D),qr(q.size()),
    operands(6*256*D,0xcccc),work(32*D,-11.f){
    for(int i=0;i<int(q.size());++i){q[i]=0x3000+i%3100;qr[i]=0x4100+i%2300;}
  }
  bool Physical(int64_t pos,int64_t& block,int64_t& inpage){
    if(pos/128==failColumn){error=1;return false;}
    block=pos/g.blockTokens; inpage=pos%g.blockTokens; return true;
  }
  void DataCopyPad(Tensor<int64_t> dst, int64_t& x, DataCopyExtParams spec,
                   DataCopyPadExtParams<int64_t>) {
    assert(spec.bytes/8<=unsigned(dst.n));
    std::copy_n(&x,spec.bytes/8,dst.p);
  }
  void DataCopyPad(Tensor<uint16_t> dst,uint16_t& x,DataCopyExtParams spec,
                   DataCopyPadExtParams<uint16_t>) {
    assert(spec.bytes==2*D && spec.rows*D<=unsigned(dst.n));
    for(unsigned i=0;i<spec.rows;++i) {
      auto *p=&x+i*(spec.bytes+spec.stride)/2;
      if(kind==1){
        int offset=0;
        const auto ptr=reinterpret_cast<uintptr_t>(p);
        if(ptr>=reinterpret_cast<uintptr_t>(wk.data()) &&
            ptr<reinterpret_cast<uintptr_t>(wk.data()+wk.size())) offset=p-wk.data();
        else offset=p-wv.data();
        const int index=offset/g.windowStride*g.tagStride+(offset%g.windowStride/D)/g.hk;
        assert(wt.at(index)>=0); // no poisoned slot may be read
        reads.push_back(offset);
      }
      std::copy_n(p,D,dst.p+i*D);
    }
  }
  void DataCopy(Tensor<uint16_t> dst,uint16_t& src,int n) {
    assert(n<=dst.n);std::copy_n(&src,n,dst.p);++queryCopies;
  }
  template<class T> void DataCopy(T& dst,Tensor<T> src,int n) {
    assert(n>0 && n<=src.n);std::copy_n(src.p,n,&dst);
  }
};
struct Old:Reader {
// OLD
};
struct New:Reader {
// NEW
};
int main(){
  Old old;
  New fast;
  for(int hk:{1,2}) for(int group:{1,6,8}) for(int qc:{1,2,3,4})
  for(int l:{0,1}) for(int kind:{0,1,2}) for(bool bad:{false,true}) {
    for(Reader* p:{static_cast<Reader*>(&old),static_cast<Reader*>(&fast)}) {
      p->g.hk=hk; p->kvhead=hk-1;p->g.hq=group*hk;p->qcount=qc;p->lane=l;p->kind=kind;
      p->error=3;p->queryCopies=0;
      const int ix=(p->qbegin*p->g.hq+(hk-1)*group)*256;
      p->q[ix]=p->qr[ix]=bad?0x7fc0:0x3f80;
      std::fill_n(p->work.begin(),32*256,-11.f);
      std::fill_n(p->operands.begin(),32*256,0xcccc);
    }
    old.LoadQueries(); fast.LoadQueries();
    assert(old.error==fast.error && old.operands==fast.operands);
    if(hk==1)assert(fast.queryCopies<=1);
    old.ClearPaddedScores(); fast.ClearPaddedScores();
    for(int row=l*16;row<(l+1)*16;++row)
      assert(fast.work[row*256]==(row<qc*group?0.f:-11.f));
  }
  for(int hk:{1,2}) for(int ctx:{23,319,320,511,512,513,700,1024})
  for(int mode=0;mode<5;++mode) for(int kind:{1,2}) {
    for(Reader* p:{static_cast<Reader*>(&old),static_cast<Reader*>(&fast)}) {
      p->g.hk=hk;p->kvhead=hk-1;p->kind=kind;p->context=ctx;
      p->failColumn=(mode==4?0:-1);
      p->error=3;
      std::fill(p->wt.begin(),p->wt.end(),-1);
      for(int c=0;c<std::min(319,ctx);++c) {
        int pos=old.LogicalPosition(c);
        int page=pos/512,inpage=pos%512;
        int row=pos<64?pos:64+inpage%259;
        auto index=page*323+row;
        bool poison=(mode==1 && c%17==0)||(mode==2 && c%11==0);
        p->wt[index]=poison?-1:inpage;
        int off=page*p->g.windowStride+(row*hk+hk-1)*256;
        p->wk[off]=(poison || (mode && c%13==5))?0x7fc0:0x3f80;
        p->wv[off]=(poison || (mode && c%11==8))?0x7f80:0x4000;
      }
    }
    int lower=kind==2?ctx:0;
    int upper=kind==2?ctx+256:std::min(ctx,319);
    for(int start=lower;start<upper;start+=89)
    for(int size:{1,15,16,17,63,64,65,106,127,128,129,255,256}) {
      fast.kvend=old.kvend=std::min(start+size,upper);
      for(int l=0;l<2;++l)for(int sub=0;sub<2;++sub){
        old.lane=fast.lane=l;
        int offset=(2*sub+l)*64;
        int substart=start+sub*128;
        if(start+offset>=fast.kvend)continue;
        int live=std::min(64,int(fast.kvend)-start-offset);
        int publish=std::min(64,fast.TailColumns(start)-offset);
        assert(publish==(live+15)/16*16);
        for(bool v:{false,true}) {
          old.reads.clear();fast.reads.clear();
          old.error=fast.error=3;
          int begin=(offset+int(v)*256)*256;
          std::fill_n(fast.operands.begin()+begin,64*256,0xcccc);
          old.LoadPrecise(substart,v);
          fast.LoadPrecise(substart,v,publish);
          assert(old.error==fast.error && old.reads==fast.reads);
          old.PublishKv(v,sub);fast.PublishKv(v,sub,publish);
          assert(std::equal(old.operands.begin()+begin,old.operands.begin()+begin+publish*256,
                            fast.operands.begin()+begin));
          if(publish<64)assert(fast.operands[begin+publish*256]==0xcccc);
        }
      }
    }
  }
  assert(certs>0);
  // Zero history lanes must scrub both ping-pong slots even with poisoned UB.
  fast.liveKvRows=0;
  for(int b:{0,1})for(int l:{0,1})for(int sub:{0,1})for(bool v:{false,true}) {
    fast.lane=l;
    fast.PipelinePublishKv(v,sub,b);
  }
  for(int b:{0,1})for(int i=0;i<2*256*256;++i)assert(fast.operands[b*4*256*256+i]==0);
}
"""
    src = tmp_path / "decode.cpp"
    src.write_text(harness.replace("// OLD", methods(RELEASE)).replace("// NEW", methods(SERVING)))
    exe = tmp_path / "decode"
    subprocess.run([compiler, "-std=c++17", "-O2", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=30)
