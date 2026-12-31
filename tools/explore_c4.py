"""Schedule independent C4 K/V loads using the existing dual B1 slots."""

from tools.explore_precise import optimize as optimize_precise
from tools.generate_official_attention import edit_function, replace


def _cube(source: str) -> str:
    return replace(source, '''      CrossCoreWaitFlag(kVectorReady);
      Matmul(qOffset,kOffset,scoreOffset,rows,kKvRows,D);
      CrossCoreSetFlag<2,PIPE_FIX>(kCubeReady);
      CrossCoreWaitFlag(kVectorReady);
      Matmul(pOffset,vOffset,pvOffset,rows,D,kKvRows,false,false);''', '''      const int64_t current=DirectCurrent(start);
      CrossCoreWaitFlag(kVectorReady);
      LoadResidentB(kOffset,0,false,current);
      MatmulResidentB(qOffset,scoreOffset,rows,kKvRows,D,0);
      CrossCoreSetFlag<2,PIPE_FIX>(kCubeReady);
      // The first ready token covers K and V. Fill the other B1 slot
      // while AIV computes softmax. P still needs the second ready token.
      LoadResidentB(vOffset,1,false,current,true);
      CrossCoreWaitFlag(kVectorReady);
      MatmulResidentB(pOffset,pvOffset,rows,D,kKvRows,1,false);''')


def optimize(source: str) -> str:
    return edit_function(optimize_precise(source), 'CubeTask', _cube)
