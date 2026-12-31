"""Exercise generated Q1/Q4 and C4/C16 packed reads with a host DMA recorder."""
import shutil
import subprocess

import pytest

from tools import generate_official_attention as gen

KERNELS = gen.ROOT / "csrc/kernels"


def method(source, name):
    return source[slice(*gen.function_bounds(source, name))]


def code(source):
    return [line for line in source.splitlines() if not line.lstrip().startswith("//")]


def test_all_readers_limit_only_packed_dma_to_the_shared_mask_cut():
    readers = sorted(KERNELS.glob("attention_cv_official_*.cpp"))
    assert len(readers) == 10
    for path in readers:
        source = path.read_text()
        decode = path.stem.endswith("decode")
        loader = "LoadPackedInto" if decode else "LoadPacked"
        family = "decode" if decode else "cluster4"
        base = (KERNELS / f"attention_cv_aligned_{family}.cpp").read_text()
        assert f"kHalfKv={64 if decode else 16};" in source
        if not decode:
            assert "kHistoryHalfKv=32;" in source
        assert f"const int64_t cut={gen.FORWARD_CUT};" in method(source, "Softmax")
        assert "Min64(tileEnd,Min64(context,Min64(cut,position+1)))" in source
        # Undo only the row-count clamp, then compare the full loader including
        # page splits, zeroing, pointer arithmetic and synchronization.
        body = method(source, loader)
        cut_line = f"    const int64_t historyEnd=Min64(kvend,{gen.FORWARD_CUT});"
        assert cut_line in body
        restored = body.replace(cut_line + "\n", "").replace("historyEnd-", "kvend-")
        assert code(restored) == code(method(base, loader))
    # recent=0 is exercised defensively at the loader below. The serving ABI
    # rejects it, including in task preparation, where a window is mandatory.
    bindings = (gen.ROOT / "csrc/official_attention_bindings.cpp").read_text()
    assert bindings.count("TORCH_CHECK(sink>=0 && recent>0") == 3


def test_actual_loaders_match_visible_history_at_every_lane_and_page(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a C++ compiler")
    decode = (KERNELS / "attention_cv_official_decode.cpp").read_text()
    cluster = (KERNELS / "attention_cv_official_cluster4.cpp").read_text()
    methods = method(decode, "LoadPackedInto") + "\n" + method(cluster, "LoadPacked")
    # Preserve the production loader bodies. Simulate a non-contiguous block
    # table and record the logical token each DMA writes into the padded UB.
    harness = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#define __aicore__
enum class HardEvent { V_MTE2, MTE2_V };
enum class TPosition { VECCALC };
template<TPosition> struct TBuf {
  template<class T> TBuf Get() const { return {}; }
  template<class T> TBuf ReinterpretCast() const { return {}; }
  int64_t operator[](int64_t offset) const { return offset; }
};
struct DataCopyExtParams { int rows, bytes; uint32_t stride, dst, pad; };
template<class T> struct DataCopyPadExtParams { bool enabled; int a,b,c; };
int64_t Min64(int64_t a,int64_t b) { return std::min(a,b); }
int64_t Max64(int64_t a,int64_t b) { return std::max(a,b); }

TBuf<TPosition::VECCALC> packedBuf,bytes;
template<int kHalfKv, int capacity> struct Reader {
  static constexpr int kSlotBytes=144, kPackedStride=160, kHistoryHalfKv=32;
  struct { int64_t sink, recent, hk=4, ssmOffset=17, pageStride=128*4*144; } g;
  int64_t context, kvend, kvhead=2, lane;
  int liveKvRows, stage=0;
  int64_t loaded[capacity];
  template<HardEvent event> void Fence() {
    assert(stage==(event==HardEvent::V_MTE2 ? 1 : 2));
    stage=event==HardEvent::V_MTE2 ? 2 : 0;
  }
  void Duplicate(TBuf<TPosition::VECCALC>, uint16_t value, int n) {
    assert(stage==0 && value==0 && n*2==capacity*kPackedStride);
    stage=1;
    std::fill_n(loaded,capacity,-1);
  }
  bool Physical(int64_t pos,int64_t& block,int64_t& inpage) {
    assert(pos>=g.sink && pos<kvend && context-pos>=g.recent);
    block=4096-pos/128;
    inpage=pos%128;
    return true;
  }
  void DataCopyPad(int64_t dst,int64_t src,DataCopyExtParams d,DataCopyPadExtParams<uint8_t>) {
    assert(stage==2 && d.rows>0 && d.bytes==kSlotBytes && d.stride==(g.hk-1)*kSlotBytes);
    assert(dst>=0 && dst%kPackedStride==0 && dst/kPackedStride+d.rows<=capacity);
    const auto slot=(src-g.ssmOffset)/kSlotBytes;
    assert(slot%g.hk==kvhead && (slot/g.hk)%128+d.rows<=128);
    const auto pos=(4096-slot/g.hk/128)*128+(slot/g.hk)%128;
    for(int i=0;i<d.rows;++i) {
      auto& row=loaded[dst/kPackedStride+i];
      assert(row==-1);
      row=pos+i;
    }
  }
  // LOADERS
  void run() {
    for(int ctx:{0,1,15,16,17,31,32,33,63,64,65,127,128,129,255,256,257,
                 318,319,320,382,383,384,510,511,512,513,768,2304,32768})
    for(int sink:{0,4,32,129}) for(int recent:{0,1,2,64,128,256,1024})
    for(int splits:{1,2,3,8,32}) {
      context=ctx; g.sink=sink; g.recent=recent;
      const int first=std::min(ctx,sink), width=(ctx-first+splits-1)/splits;
      int total=0;
      for(int split=0;split<splits;++split) {
        const int begin=std::min(ctx,first+split*width);
        kvend=std::min(ctx,begin+width);
        for(int tile=begin;tile<kvend;tile+=256)
        for(int start=tile;start<tile+256;start+=2*capacity)
        for(lane=0;lane<2;++lane) {
          if constexpr(kHalfKv==64) LoadPackedInto(start,packedBuf);
          else LoadPacked(start);
          int live=0;
          for(int i=0;i<capacity;++i) {
            const int pos=start+(2*(i/kHalfKv)+lane)*kHalfKv+i%kHalfKv;
            const bool visible=pos<kvend && pos>=sink && ctx-pos>=recent;
            assert(loaded[i]==(visible ? pos : -1));
            // Every query shares the same initial history, even when the
            // prefill spans several query tiles. Only current tokens advance.
            for(int q:{0,1,3,20,335,16383}) {
              const int cut=std::max(first,ctx+1-recent);
              assert(visible==(pos>=sink && pos<std::min({int(kvend),ctx,cut,ctx+q+1})));
            }
            live+=visible;
          }
          assert(stage==0 && liveKvRows==live);
          total+=live;
        }
      }
      assert(total==std::max(0,ctx-first-std::max(0,recent-1)));
    }
  }
};

int main() {
  Reader<64,64>{}.run();
  Reader<16,32>{}.run();
}
"""
    source = tmp_path / "history_dma.cpp"
    source.write_text(harness.replace("// LOADERS", methods))
    binary = tmp_path / "history_dma"
    subprocess.run([compiler, "-std=c++17", "-O2", str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)
