"""Shared edits for the two serving prefill readers, leaving control kernels intact."""

from tools.generate_official_attention import edit_function, replace


def _window(source: str) -> str:
    source = replace(source, '''      Duplicate(batch.ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),rows*D);
      Fence<HardEvent::V_MTE2>();
      for(int32_t begin=0;begin<rows;) {
        if(tags.GetValue(begin)!=inpage+begin) {++begin;continue;}
        int32_t end=begin+1;''', '''      int32_t valid=0;
      while(valid<rows && tags.GetValue(valid)==inpage+valid)++valid;
      const bool allValid=valid==rows;
      if(!allValid)Duplicate(batch.ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),rows*D);
      Fence<HardEvent::V_MTE2>();
      for(int32_t begin=0;begin<rows;) {
        if(!allValid && tags.GetValue(begin)!=inpage+begin) {++begin;continue;}
        int32_t end=allValid?rows:begin+1;''')
    return replace(source, '''      for(int32_t row=0;row<rows;++row) {
        if(tags.GetValue(row)!=inpage+row) {error=4;continue;}''', '''      if(allValid) {
        // Cast has consumed batch. Use its dead storage only after PIPE_V,
        // and finish all reads before the next DMA or BF16 publication.
        auto finiteWork=naturalBuf.Get<float>(rows*D);
        if(!oscar_official_finite::FiniteRows256(check,dst[j*D],finiteWork,rows))error=2;
        PipeBarrier<PIPE_V>();
      } else for(int32_t row=0;row<rows;++row) {
        if(tags.GetValue(row)!=inpage+row) {error=4;continue;}''')


def _precise(source: str) -> str:
    source = replace(source, '''    Duplicate(dst,0.0F,kElements);PipeBarrier<PIPE_V>();
    if(kind==2) {''', '''    if(kind==2) {''')
    source = replace(source, '''      if(rows==0)return;
      const int64_t token=requestBegin+start+lane*kHalfKv-context;
      if(token<0 || token+rows>g.tokens) {error=1;return;}''', '''      const int64_t token=requestBegin+(start-context)+lane*kHalfKv;
      if(rows==0 || token<0 || token>g.tokens-rows) {
        if(rows!=0)error=1;
        Duplicate(dst,0.0F,kElements);PipeBarrier<PIPE_V>();
        return;
      }
      // DMA and Cast overwrite every valid row. Only a partial last
      // subtile needs zero padding; never convert uninitialized BF16.
      if(rows<kHalfKv)Duplicate(dst[rows*D],0.0F,(kHalfKv-rows)*D);''')
    source = replace(source, '''      Duplicate(batch.ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),kElements);
      Fence<HardEvent::V_MTE2>();''', '''      Fence<HardEvent::V_MTE2>();''')
    source = replace(source, 'Cast(dst,batch,RoundMode::CAST_NONE,kElements);',
                     'Cast(dst,batch,RoundMode::CAST_NONE,rows*D);')
    return replace(source, '    if(kind==1) {LoadWindowRuns(start,value);return;}', '''    Duplicate(dst,0.0F,kElements);PipeBarrier<PIPE_V>();
    if(kind==1) {LoadWindowRuns(start,value);return;}''')


def _vector(source: str) -> str:
    source = replace(source, '      // Four bounded 32-token subtiles fill one 128-token K/V work unit.',
                     '      // Each KV256 tile is either staged or read directly from the current chunk.')
    return replace(source, '''        for(int32_t subtile=0;subtile<kKvSubtiles;++subtile) {
          const int64_t subStart=start+subtile*(2*kHalfKv);
          LoadPrecise(subStart,false);PublishKv(false,subtile);
          LoadPrecise(subStart,true);PublishKv(true,subtile);
        }''', '''        const bool direct=DirectCurrent(start)>=0;
        for(int32_t subtile=0;subtile<kKvSubtiles;++subtile) {
          const int64_t subStart=start+subtile*(2*kHalfKv);
          // Keep both lanes' original finite checks and K-before-V error
          // order even when Cube can read the same BF16 operands in place.
          LoadPrecise(subStart,false);
          if(!direct)PublishKv(false,subtile);
          LoadPrecise(subStart,true);
          if(!direct)PublishKv(true,subtile);
        }
        if(direct)Fence<HardEvent::V_MTE3>();''')


def _load_b(source: str) -> str:
    source = replace(source, 'bool rotation=false) {',
                     'bool rotation=false,\n      int64_t current=-1,bool value=false) {')
    source = replace(source, '    if(rotation)DataCopy(local,rv,copy);else DataCopy(local,operands[2*b],copy);',
                     '''    if(current>=0) {
      if(value)DataCopy(local,cv[current*D],copy);
      else DataCopy(local,ck[current*D],copy);
    } else if(rotation)DataCopy(local,rv,copy);
    else DataCopy(local,operands[2*b],copy);''')
    return '''  // Both AIC and AIV use the same task metadata, never data-dependent
  // validation results. The binding enforces contiguous, read-only BF16
  // [tokens,heads,D] operands. No strided head or partial tail may bypass GM.
  __aicore__ int64_t DirectCurrent(int64_t start) const {
    if(kind!=2 || g.hk!=1 || !currentAligned || start<context ||
        kvend-start<kKvRows || start-context>g.tokens-requestBegin-kKvRows)return -1;
    return requestBegin+(start-context);
  }
''' + source


def optimize(source: str) -> str:
    source = replace(source, '    g=geometry;', '''    g=geometry;
    // Contiguous slices may still have a nonzero storage offset.
    currentAligned=((reinterpret_cast<uint64_t>(key)|reinterpret_cast<uint64_t>(value))&31U)==0;''')
    source = replace(source, '  int32_t statsMember=0;', '''  bool currentAligned=false;
  int32_t statsMember=0;''')
    # The packed DMA loader reports the number of rows before the common
    # precision cut. Keep the original zero-padded B1 footprint and flags.
    source = replace(source, '  __aicore__ void Unpack(bool value) {',
                     '''  __aicore__ void Unpack(bool value) {
    if(liveKvRows==0)return;''')
    source = replace(source, '    oscar_bf16::CastRne(rounded,src,kHistoryElements);',
                     '''    // A masked history lane has no valid metadata and owns two
    // disjoint H16 output spans. Publish both even on workspace reuse.
    if(liveKvRows==0)
      Duplicate(rounded.ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),kHistoryElements);
    else oscar_bf16::CastRne(rounded,src,kHistoryElements);''')
    for method, edit in (('LoadWindowRuns', _window), ('LoadPrecise', _precise),
                         ('VectorTask', _vector), ('LoadResidentB', _load_b)):
        source = edit_function(source, method, edit)
    return source
