"""Exercise the generated prefill readers with byte-addressable host DMA mocks."""

import shutil
import subprocess

import pytest

from tools.generate_cluster_pipeline_attention import candidate
from tools.generate_official_attention import function_bounds


def method(source, name):
    return source[slice(*function_bounds(source, name))]


def direct(source):
    first = source.index('  __aicore__ int64_t DirectCurrent(')
    return source[first:source.index('  __aicore__ void LoadResidentB(', first)]


@pytest.mark.parametrize('size,resident', [(4, True), (16, False)])
def test_immutable_current_kv_and_p_ready_order(size, resident, tmp_path):
    source = candidate(size, resident=resident)
    load = method(source, 'LoadResidentB')
    for operand in ('ck[current*D]', 'cv[current*D]', 'operands[2*b]'):
        assert load.index('MTE1_MTE2') < load.index(operand) < load.index('MTE2_MTE1')
    vector = method(source, 'VectorTask')
    assert 'const bool direct=DirectCurrent(start)>=0;' in vector
    for value in ('true', 'false'):
        assert f'LoadPrecise(subStart,{value});\n          if(!direct)PublishKv({value},subtile);' in vector
    assert vector.index('if(direct)Fence<HardEvent::V_MTE3>();') < vector.index('CrossCoreSetFlag')
    assert 'Fence<HardEvent::MTE3_V>();' in method(source, 'PublishKv')
    assert 'reinterpret_cast<uint64_t>(key)|reinterpret_cast<uint64_t>(value)' in method(source, 'Init')
    methods = direct(source) + load + method(source, 'CubeTask')
    _run(tmp_path, CUBE.replace('// METHODS', methods).replace('IS_C4', str(int(resident))))


def _run(tmp_path, text):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('host C++ compiler required')
    source = tmp_path / 'precise.cpp'
    source.write_text(text)
    exe = tmp_path / 'precise'
    subprocess.run([compiler, '-std=c++17', '-O1', str(source), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=10)


def test_precise_dma_bounds_padding_and_error_order(tmp_path):
    sources = [candidate(4, resident=True), candidate(16)]
    bodies = [direct(s) + '\n'.join(method(s, name) for name in ('LoadWindowRuns', 'LoadPrecise'))
              for s in sources]
    assert bodies[0] == bodies[1]
    _run(tmp_path, HARNESS.replace('// GENERATED', bodies[0]))


HARNESS = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <vector>
#define __aicore__
using bfloat16_t=uint16_t;
enum class HardEvent { V_MTE2,S_MTE2,MTE2_S,MTE2_V,S_V,V_S };
enum class RoundMode { CAST_NONE };
enum { PIPE_V=0 };
template<HardEvent> void Fence(){}
template<int> void PipeBarrier(){}
struct DataCopyExtParams {int rows;uint32_t bytes,stride,dst,pad;};
template<class T> struct DataCopyPadExtParams {bool enabled;int a,b,c;};
int64_t Max64(int64_t a,int64_t b){return std::max(a,b);}
int64_t Min64(int64_t a,int64_t b){return std::min(a,b);}
template<class T> struct Tensor {
  T *ptr;
  Tensor operator[](int64_t i) const {return {ptr+i};}
  T GetValue(int64_t i) const {return ptr[i];}
  template<class U> Tensor<U> ReinterpretCast(){return {reinterpret_cast<U*>(ptr)};}
};
struct Buf {
  alignas(32) uint8_t mem[32768];
  template<class T> Tensor<T> Get(int n=0){assert(n*sizeof(T)<=sizeof(mem));return {reinterpret_cast<T*>(mem)};}
};
template<class T> void Duplicate(Tensor<T> dst,T value,int n){std::fill_n(dst.ptr,n,value);}
void Cast(Tensor<float> dst,Tensor<bfloat16_t> src,RoundMode,int n){
  for(int i=0;i<n;++i){
    const uint32_t word=uint32_t(src.ptr[i])<<16;
    std::memcpy(dst.ptr+i,&word,sizeof(word));
  }
}
bool Finite(float v){return std::isfinite(v);}
void ReduceSum(Tensor<float> dst,Tensor<float> src,Tensor<float>,int n){
  float sum=0;for(int i=0;i<n;++i)sum+=src.ptr[i];dst.ptr[0]=sum;
}
namespace oscar_official_finite {
int checks=0;
bool FiniteRows256(Tensor<float> check,Tensor<float> src,Tensor<float> work,int rows){
  ++checks;
  assert(rows>0 && rows<=16);
  std::fill_n(work.ptr,rows*256,-100.0f); // poison dead BF16 staging
  bool ok=true;
  for(int r=0;r<rows;++r){
    ReduceSum(check,src[r*256],check[16],256);ok &= Finite(check.ptr[0]);
  }
  return ok;
}
}
struct Reader {
  static constexpr int D=256,kKvRows=256,kHalfKv=16,kHistoryHalfKv=32,kElements=D*kHalfKv;
  struct {int64_t tokens=550,hk=1,sink=0,recent=16,speculative=3,blockTokens=128,tagStride=19,windowStride=19*D;}g;
  Buf naturalBuf,dequantBuf,qBf16Buf,scratchBuf,addressBuf,packedBuf;
  int64_t kind=2,context=16384,requestBegin=17,kvend,kvhead=0,lane=0;
  int error=0,reads=0;
  bool currentAligned=true;
  std::vector<uint16_t> keys=std::vector<uint16_t>(2*g.tokens*D,0x3f80);
  std::vector<uint16_t> vals=std::vector<uint16_t>(2*g.tokens*D,0x4000);
  int64_t tags[19];
  Tensor<uint16_t> ck{keys.data()},cv{vals.data()},wk=ck,wv=cv;
  Tensor<int64_t> wt{tags};
  int64_t LogicalPosition(int64_t candidate){return candidate;}
  bool Physical(int64_t pos,int64_t& block,int64_t& inpage){block=0;inpage=pos;return true;}
  template<class T> void DataCopyPad(Tensor<T> dst,Tensor<T> src,DataCopyExtParams p,DataCopyPadExtParams<T>){
    for(int i=0;i<p.rows;++i){
      auto* row=src.ptr+i*((p.bytes+p.stride)/sizeof(T));
      if constexpr(sizeof(T)==2){
        assert(p.bytes==2*D && p.stride==(g.hk-1)*2*D);
        // Tests poison invalid ring slots. They must never be read.
        assert(*row!=0xdead);
        ++reads;
      }
      std::memcpy(dst.ptr+i*(p.bytes/sizeof(T)),row,p.bytes);
    }
  }
  void DataCopy(Tensor<uint16_t> dst,Tensor<uint16_t> src,int n){assert(false);}
  // GENERATED
  void test(){
    int64_t start=context+37;
    for(int hk:{1,2}) for(bool aligned:{true,false})for(int len:{1,15,16,17,127,255,256,257,496}){
      g.hk=hk;currentAligned=aligned;kvhead=hk-1;kvend=start+len;
      assert(DirectCurrent(start)==((hk==1 && aligned && len>=256)?54:-1));
      for(lane=0;lane<2;++lane)for(int off=0;off<512;off+=32)for(bool value:{false,true}){
        const int n=std::clamp(len-off-int(lane)*16,0,16);
        auto dst=dequantBuf.Get<float>();
        std::fill_n(dst.ptr,kElements,-3.0f);
        reads=error=0;LoadPrecise(start+off,value);
        assert(reads==n && error==0);
        for(int i=0;i<kElements;++i)assert(dst.ptr[i]==(i<n*D?(value?2.f:1.f):0.f));
      }
    }
    currentAligned=true;g.hk=1;kvhead=0;lane=0;kvend=start+256;
    assert(DirectCurrent(start)==54);
    keys[54*D]=0x7fc0;
    LoadPrecise(start,false);assert(error==2);keys[54*D]=0x3f80;
    g.tokens=309;assert(DirectCurrent(start)==-1);
    g.tokens=69;error=reads=0;LoadPrecise(start,false);assert(error==1 && reads==0);
    for(int i=0;i<kElements;++i)assert(dequantBuf.Get<float>().ptr[i]==0);
    kind=1;g.tokens=550;context=128;kvend=16;
    assert(DirectCurrent(0)==-1);
    for(int bad:{-1,0,4,12,15})for(int nan:{-1,1,4,10,14}){
      error=reads=oscar_official_finite::checks=0;
      int expected=0;
      for(int r=0;r<16;++r){
        tags[r]=r==bad?-1:r;
        keys[r*D]=r==bad?0xdead:(r==nan?0x7fc0:0x3f80);
        if(r==bad)expected=4;else if(r==nan)expected=2;
      }
      LoadPrecise(0,false);
      assert(reads==16-(bad>=0) && error==expected);
      assert(oscar_official_finite::checks==(bad<0));
      if(bad>=0)for(int j=0;j<D;++j)assert(dequantBuf.Get<float>().ptr[bad*D+j]==0.0f);
    }
  }
};
int main(){Reader r;r.test();}
"""


CUBE = r"""
#include <cassert>
#include <cstdint>
#define __aicore__
enum class HardEvent {MTE1_MTE2,MTE2_MTE1};
enum {PIPE_FIX=0,kVectorReady=8,kCubeReady=9};
using bfloat16_t=uint16_t;
struct Nd2NzParams {
  int ndNum,nValue,dValue,srcNdMatrixStride,srcDValue,dstNzC0Stride,dstNzNStride,dstNzMatrixStride;
};
struct Addr {
  int64_t base=0;
  template<class T> Addr Get(){return *this;}
  Addr operator[](int64_t i){return {base+i};}
};
struct Cube {
  static constexpr int D=256,kKvRows=256,qcount=21;
  struct {int64_t hk=1,hq=6,tokens=900;} g;
  int64_t kind=2,context=8192,requestBegin=17,kvbegin=context+3,kvend=kvbegin+512+7;
  int64_t kOffset=100,vOffset=200,pOffset=300,qOffset=400,pvOffset=500,scoreOffset=600;
  Addr residentB,ck{1000000},cv{2000000},operands{3000000},rv{4000000};
  bool currentAligned;
  int event=0,tile=0,ownership=0;
  template<HardEvent e> void Fence(){
    if(e==HardEvent::MTE1_MTE2){assert(ownership==0);ownership=1;}
    else {assert(ownership==2);ownership=0;}
  }
  void DataCopy(Addr local,Addr src,Nd2NzParams p){
    assert(ownership==1 && p.ndNum==1 && p.nValue==D && p.dValue==D && p.srcDValue==D);
    ownership=2;
    assert(event==1 || event==4);
    bool value=event==4;
    assert(local.base==(value && IS_C4 ? 65536 : 0));
    int64_t expected=operands.base+2*(value?vOffset:kOffset);
    if(kind==2 && g.hk==1 && currentAligned && tile<2)
      expected=(value?cv.base:ck.base)+(20+256*tile)*D;
    assert(src.base==expected);
    ++event;
  }
  void CrossCoreWaitFlag(int flag){
    assert(flag==kVectorReady);
    assert(event==0 || event==5 || event==8);
    if(event==8){event=0;++tile;}else ++event;
  }
  template<int,int> void CrossCoreSetFlag(int flag){
    assert(flag==kCubeReady && (event==3 || event==7));++event;
  }
  void MatmulResidentB(int64_t a,int64_t c,int m,int n,int k,
#if IS_C4
      int slot,
#endif
      bool transposeB=true){
    assert(ownership==0 && (event==2 || event==6));
    bool pv=event==6;
    assert(a==(pv?pOffset:qOffset) && c==(pv?pvOffset:scoreOffset));
    assert(n==D && k==D && m==126/g.hk && transposeB!=pv);
#if IS_C4
    assert(slot==int(pv));
#endif
    ++event;
  }
  // METHODS
};
int main(){
  for(int kind=1;kind<=2;++kind)for(int heads=1;heads<=2;++heads)for(int i=0;i<2;++i){
    Cube c;c.kind=kind;c.g.hk=heads;c.currentAligned=i;
    c.CubeTask();assert(c.event==0 && c.tile==3 && c.ownership==0);
  }
}
"""
