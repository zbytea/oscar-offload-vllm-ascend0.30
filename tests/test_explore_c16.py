"""Execute the generated C16 ownership and Cube protocol on a host recorder.

No device arithmetic is substituted. The recorder exercises the actual traversal
with request boundaries, padding, bad leaders, several head/split geometries and
the actual flag/atomic ordering in each legal round size.
"""
from pathlib import Path
import shutil
import subprocess

import pytest

from tools.generate_official_attention import function_bounds

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (ROOT / 'csrc/kernels/attention_cv_official_pipeline_cluster16.cpp').read_text()


def _build(tmp_path, text):
    compiler = shutil.which('c++')
    if not compiler:
        pytest.skip('host C++ compiler unavailable')
    path = tmp_path / 'test.cpp'
    path.write_text(text)
    binary = tmp_path / 'test'
    subprocess.run([compiler, '-std=c++17', '-O1', '-I', str(ROOT / "csrc/include"),
                    str(path), '-o', str(binary)], check=True)
    subprocess.run([str(binary)], check=True, timeout=30)


def test_wave_exactly_once_and_balanced(tmp_path):
    _build(tmp_path, r"""
#include "oscar_c16_wave.h"
#include <cassert>
#include <vector>
using namespace oscar_ascend_schedule;
int main() {
  for(int cores=1;cores<=32;cores++) for(int n=1;n<=256;n++) {
    const auto wave=PlanC16Wave(n,cores,336*n,6,1);
    assert(wave.Items(n)<=((n+cores-1)/cores)*cores);
    std::vector<int> seen(16*n,0);
    for(int i=0;i<wave.Items(n);i++) {
      int b=wave.Bucket(i), k=wave.Size(i), s=wave.First(i);
      assert(k==16 || k==8 || k==4);
      assert(s>=0 && s+k<=16 && s%k==0 && b>=0 && b<n);
      for(int j=0;j<k;j++) seen.at(b*16+s+j)++;
    }
    for(int v:seen)assert(v==1);
    assert(PlanC16Wave(n,cores,336*n,6,2).Items(n)==n);
    assert(PlanC16Wave(n,cores,336*n,8,1).Items(n)==n);
  }
  auto a=PlanC16Wave(24,20,8192,6,1), b=PlanC16Wave(48,20,16384,6,1);
  assert(a.Items(24)==36 && a.Size(20)==4 && a.Size(19)==16);
  assert(b.Items(48)==56 && b.Size(40)==8 && b.Size(39)==16);
}
""")


def test_generated_two_pass_ownership(tmp_path):
    process = SOURCE[slice(*function_bounds(SOURCE, 'Process'))]
    states = SOURCE[SOURCE.index('struct TaskState'):SOURCE.index('template<int32_t D> class AttentionCv')]
    methods = SOURCE[SOURCE.index('  __aicore__ TaskState CurrentTask'):SOURCE.index('  __aicore__ void InitIndices')]
    _build(tmp_path, r"""
#include "oscar_cv_schedule.h"
#include "oscar_c16_wave.h"
#include <algorithm>
#include <cassert>
#include <vector>
#define __aicore__
#define ASCEND_IS_AIC (cube)
#define ASCEND_IS_AIV (!cube)
enum class CacheLine { ENTIRE_DATA_CACHE, SINGLE_CACHE_LINE };
enum class DcciDst { CACHELINE_OUT };
template<class T,CacheLine C,DcciDst D=DcciDst::CACHELINE_OUT>
void DataCacheCleanAndInvalid(int64_t) {}
int64_t Min64(int64_t a,int64_t b){return std::min(a,b);}
""" + states + r"""
struct Reader {
  const int64_t kQueryRows=128, kKvRows=256;
  struct Geometry {int64_t tokens,hq,hk,requests,splits;} g;
  struct {void End(){}} mm;
  struct {void SetValue(int64_t,int64_t){} int operator[](int){return 0;}} clusterStats;
  int64_t taskGm=0,counters[8]={},coreIndex,qOffset;
  int64_t qbegin,qcount,kvhead,kvbegin,kvend,request,split,kind,context,requestBegin;
  int32_t taskError;
  int64_t cores;
  bool cube;
  std::vector<TaskState> tasks;
  std::vector<int> owners, visits, clusters;
  int64_t GetBlockNum(){return cores;}
  void LoadTask(int64_t id){UseTask(tasks.at(id));}
  void PublishStatus(int64_t id,int){++visits.at(id);}
  void PublishEmpty(int64_t id,int){++visits.at(id);}
  void CubeTask(){}
  void VectorTask(int64_t id){++visits.at(id);}
  void CubeCluster(TaskState* m,int n) {
    assert(n==4 || n==8 || n==16);
    for(int i=0;i<n;i++){
      const auto &t=m[i];
      assert(t.request==m[0].request && t.kvbegin==m[0].kvbegin && t.kvend==m[0].kvend);
      assert(owners.at(t.id)==-1);
      owners.at(t.id)=coreIndex;
    }
  }
  void VectorCluster(TaskState* m,int n) {
    for(int i=0;i<n;i++){
      assert(owners.at(m[i].id)==coreIndex);
      ++visits.at(m[i].id);
      ++clusters.at(m[i].id);
      UseTask(m[i]);
    }
  }
""" + methods + process + r"""
  void run(int n, int h, int s, int c, int boundary, int hole) {
    g={n,6*h,h,boundary==n?1:2,s};
    cores=c;
    tasks.clear();
    int64_t id=0;
    for(int t=0;t<n;t++) {
      int begin=t<boundary?0:boundary, end=t<boundary?boundary:n;
      int count=(t-begin)%21==0 ? std::min(21,end-t) : 0;
      if(t==hole || t>=n-2 && hole>=0)count=-1;
      for(int head=0;head<h;head++)for(int kind=0;kind<3;kind++)for(int k=0;k<s;k++){
        int first=kind==2?4096:64, last=kind==2?4096+t-begin+std::max(0,count):4096;
        int width=(last-first+s-1)/s;
        tasks.push_back(TaskState{id++,t,count,head,std::min(first+k*width,last),
          std::min(first+(k+1)*width,last),t<boundary?0:1,kind*s+k,kind,4096,begin,t==hole?5:0});
      }
    }
    owners.assign(id,-1);visits.assign(id,0);clusters.assign(id,0);
    for(int side=0;side<2;side++) {
      cube=side==0;
      for(coreIndex=0;coreIndex<c;coreIndex++)Process();
    }
    for(const auto &t:tasks){
      assert(visits.at(t.id)==1);
      int end=t.request==0?boundary:n, begin=t.requestBegin;
      int start=begin+((t.qbegin-begin)/336)*336;
      bool eligible=t.kind==0 && t.qcount==21 && start+336<=end && t.kvend==t.context;
      for(int i=0;i<16;i++)if(start+i*21==hole)eligible=false;
      assert(clusters.at(t.id)==int(eligible));
    }
  }
};
int main(){
  Reader r;
  for(int n: {336,337,8191,8192,9216,13824,16384}){
    for(int c: {1,8,20,24,32}) {
      r.run(n,1,1,c,n,-1);
      r.run(n,1,1,c,n/3+5,21);
    }
  }
  r.run(8192,2,1,20,375,-1);
  r.run(8192,1,2,20,375,-1);
  r.run(8192,1,1,20,8192,21*16*22+42);
}
""")


def test_cube_waits_before_atomic_and_drains_each_flag(tmp_path):
    cube = SOURCE[slice(*function_bounds(SOURCE, 'CubeCluster'))]
    _build(tmp_path, r"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
#define __aicore__
struct TaskState {int64_t kvbegin,kvend,qcount;};
struct Recorder {
  static constexpr int kClusterKvReady=8,kClusterP0=0,kClusterScore0=9,kClusterRoundDone=13;
  static constexpr int kVectorReady=8,kCubeReady=9,PIPE_FIX=0;
  static constexpr int kOffset=1,vOffset=2,D=256,kQueryRows=128,kKvRows=256;
  static constexpr int scoreOffset=0,accStateOffset=900000;
  int flags[4]={}, ack[16]={}, q=0,p=0,rounds=0,finals=0;
  int width,member=0,loaded=0;
  struct {int hq=6,hk=1;}g;
  void SelectClusterSlots(int buffer,int index){member=index;}
  void LoadResidentB(int b){
    if(b==vOffset){assert(q==width && !p); for(int x:flags)assert(x);}
    loaded=b;
  }
  int ProbabilityOffset(int q){return q;}
  void MatmulResidentB(int a,int c,int m,int n,int k,bool trans=true,uint8_t atomic=0){
    if(trans){assert(loaded==kOffset && member==q && !atomic);++q;}
    else {assert(loaded==vOffset && member==p && atomic==1 && ack[p]);
          assert(c==accStateOffset+p*kQueryRows*D);++p;}
  }
  void CrossCoreWaitFlag(int f){
    if(f<4){assert(flags[f]);++ack[flags[f]-1];flags[f]=0;}
  }
  template<int,int>void CrossCoreSetFlag(int f){
    if(f==kClusterRoundDone){
      assert(q==width && p==width);
      for(int i=0;i<width;i++){assert(ack[i]==1);ack[i]=0;}
      for(int x:flags)assert(!x);
      q=p=0;++rounds;
    } else if(q>0 && !p) {
      int slot=f-kClusterScore0;
      assert(slot>=0 && slot<4 && !flags[slot]);flags[slot]=q;
    } else {assert(f==kCubeReady);++finals;}
  }
""" + cube + r"""
};
int main(){
  for(int n:{4,8,16}){
    Recorder r;r.width=n;
    TaskState t[16]={{64,16384,21}};
    r.CubeCluster(t,n);
    assert(r.rounds==64 && r.finals==n);
  }
}
""")


def test_npu_probe_requires_actual_tail_schedule(capsys):
    import json
    from tools import check_explore_cv as probe
    probe.main(['--plan'])
    rows = json.loads(capsys.readouterr().out)
    assert [r['query'] for r in rows] == [513, 8192, 16384]
    for row, stats in zip(rows, ([6, 24], [36, 384], [56, 768])):
        assert row['mask'] == 15 and row['lazy'] and row['serving'] != row['control']
        probe.check_stats(row, 20, stats)
    with pytest.raises(RuntimeError, match="Unexpected schedule"):
        probe.check_stats(rows[1], 20, [24, 384])
