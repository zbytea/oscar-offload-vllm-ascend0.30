"""Specialize the official C16 pipeline without changing task ABI or math."""
from tools.generate_official_attention import edit_function, replace


def _process(method: str) -> str:
    # For a single segment a truncated final bucket cannot hold a complete
    # request-relative 16-tile interval. IsClusterMember rejects all such anchors.
    method = replace(method, """      const int64_t buckets=(g.tokens+bucketWidth-1)/bucketWidth;
      const int64_t segments=g.hk*g.splits;
      for(int64_t workId=coreIndex;workId<buckets*segments;workId+=GetBlockNum()) {
        const int64_t bucket=workId%buckets;
        const int64_t segment=workId/buckets;""", """      const int64_t segments=g.hk*g.splits;
      const int64_t buckets=segments==1 ? g.tokens/bucketWidth :
          (g.tokens+bucketWidth-1)/bucketWidth;
      const auto wave=oscar_ascend_schedule::PlanC16Wave(
          buckets,GetBlockNum(),g.tokens,g.hq,segments);
      const int64_t items=wave.Items(buckets);
      for(int64_t workId=coreIndex;workId<items*segments;workId+=GetBlockNum()) {
        const int64_t item=workId%items;
        const int64_t bucket=wave.Bucket(item);
        const int64_t segment=workId/items;
        const int32_t first=wave.First(item),count=wave.Size(item);""")
    method = replace(method, """          if ASCEND_IS_AIC {
            ++counters[0];counters[1]+=16;++counters[7];""", """          // All owners revalidate the same complete anchor. No request,
          // hole or error boundary can be crossed by a partial wave.
          if ASCEND_IS_AIC {
            ++counters[0];counters[1]+=count;++counters[7];""")
    method = replace(method, 'counters[4]+=15*tiles;', 'counters[4]+=(count-1)*tiles;')
    method = replace(method, 'CubeCluster(members);', 'CubeCluster(members+first,count);')
    return replace(method, 'VectorCluster(members);', 'VectorCluster(members+first,count);')


def _cluster(method: str) -> str:
    method = replace(method, 'const TaskState* members)', 'const TaskState* members,int32_t count)')
    method = replace(method, 'member<16;', 'member<count;', count=3)
    if 'void VectorCluster(' in method:
        return replace(method, 'P15 and all alpha states', 'The final P and all alpha states')
    # The last four waits protect the alpha-scaled atomic destination as
    # well as the probabilities. They cannot be removed. V is independent.
    method = replace(method, """      for(int32_t slot=0;slot<4;++slot)CrossCoreWaitFlag(kClusterP0+slot);
      // All sixteen P/alpha states are now published. K's last MTE1 read
      // is protected by the explicit B1 ownership fence inside LoadResidentB.""", """      // Start loading V while the last four softmax updates finish.
      // LoadResidentB drains K's last L0 reader before overwriting B1.""")
    return replace(method, """        SelectClusterSlots(buffer,member);
        MatmulResidentB(ProbabilityOffset""", """        // Earlier P/alpha states were acknowledged in the QK loop.
        // Drain each outstanding flag before this member's atomic PV.
        if(member>=count-4)CrossCoreWaitFlag(kClusterP0+member%4);
        SelectClusterSlots(buffer,member);
        MatmulResidentB(ProbabilityOffset""")


def _cube_task(method: str) -> str:
    method = replace(method, '      Matmul(qOffset,kOffset,scoreOffset,rows,kKvRows,D);',
                     '''      const int64_t current=DirectCurrent(start);
      LoadResidentB(kOffset,false,current);
      MatmulResidentB(qOffset,scoreOffset,rows,kKvRows,D);''')
    return replace(method, 'LoadResidentB(vOffset);', 'LoadResidentB(vOffset,false,current,true);')


def optimize(source: str) -> str:
    from tools.explore_precise import optimize as precise
    source = precise(source)
    source = replace(source, '#include "../include/oscar_cv_schedule.h"',
                     '#include "../include/oscar_cv_schedule.h"\n#include "../include/oscar_c16_wave.h"')
    source = edit_function(source, 'Process', _process)
    source = edit_function(source, 'CubeTask', _cube_task)
    for name in ('CubeCluster', 'VectorCluster'):
        source = edit_function(source, name, _cluster)
    return source
