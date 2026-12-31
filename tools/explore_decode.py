"""Reversible edits to the released official Q1/Q4 Ascend decoder.

Apply last, after the validated page map, live score and finite transforms.
Each source edit has a unique anchor in both directions. The aligned mother,
INT2 codec, ABI, numerical mode, and split/row ownership are unchanged.
"""

# Only the B1 upload moves. The same MTE1 -> MTE2 -> MTE1 sequence
# protects reuse after QK, and PV cannot consume P until the matching flag.
PREFETCH = (
    ("""  __aicore__ void Matmul(int64_t a,int64_t b,int64_t c,int32_t m,int32_t n,int32_t k,
      bool rotation=false,bool transposeB=true) {""",
     """  __aicore__ void LoadResidentB(int64_t b,int32_t n,int32_t k,
      bool rotation,bool transposeB) {"""),
    ("""    Fence<HardEvent::MTE2_MTE1>();
    mm.SetOrgShape(m,transposeB?kKvRows:D,transposeB?D:kKvRows);""",
     """    Fence<HardEvent::MTE2_MTE1>();
  }
  __aicore__ void MatmulResidentB(int64_t a,int64_t c,int32_t m,int32_t n,
      int32_t k,bool transposeB) {
    auto localB=externalB.Get<bfloat16_t>();
    mm.SetOrgShape(m,transposeB?kKvRows:D,transposeB?D:kKvRows);"""),
    ("""  __aicore__ int32_t TailColumns(int64_t start) {""",
     """  __aicore__ void Matmul(int64_t a,int64_t b,int64_t c,int32_t m,int32_t n,int32_t k,
      bool rotation=false,bool transposeB=true) {
    LoadResidentB(b,n,k,rotation,transposeB);
    MatmulResidentB(a,c,m,n,k,transposeB);
  }
  __aicore__ int32_t TailColumns(int64_t start) {"""),
    ("""      CrossCoreWaitFlag(kVectorReady);
      Matmul(pOffset,vOffset,pvOffset,rows,D,TailColumns(start),false,false);""",
     """      // K and V were both published before the first kVectorReady.
      // Overlap V upload with softmax. P is still owned by Vector.
      LoadResidentB(vOffset,D,TailColumns(start),false,false);
      CrossCoreWaitFlag(kVectorReady);
      MatmulResidentB(pOffset,pvOffset,rows,D,TailColumns(start),false);"""),
    ("""      CrossCoreWaitFlag(kPReady);
      Matmul(pOffset,vOffset+buffer*(2*kKvRows*D),pvOffset,rows,D,kKvRows,false,false);""",
     """      // kKvReady protects this V. Vector prefetches into buffer^1.
      LoadResidentB(vOffset+buffer*(2*kKvRows*D),D,kKvRows,false,false);
      CrossCoreWaitFlag(kPReady);
      MatmulResidentB(pOffset,pvOffset,rows,D,kKvRows,false);"""),
)

QUERY = (
    ("""    for(int32_t row=laneBegin;row<validEnd;++row) {""",
     """    if(g.hk==1 && validEnd>laneBegin) {
      // All GQA rows of this lane form a contiguous range. Keep the
      // original BF16 input for publication. Only validation uses FP32.
      const int32_t count=validEnd-laneBegin;
      static_assert(kLaneRows<=kHalfRows && kLaneRows<=kHalfKv && D==256,
          "query validation must fit dead K/V and score scratch");
      auto batch=naturalBuf.Get<bfloat16_t>();
      auto dense=dequantBuf.Get<float>();
      auto scratch=scoreBuf.Get<float>();
      const int64_t off=(qbegin*g.hq+laneBegin)*D;
      Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::V_MTE2>();
      DataCopy(batch,(kind==0?qr:q)[off],count*D);
      Fence<HardEvent::MTE2_V>();
      Cast(dense,batch,RoundMode::CAST_NONE,count*D);
      PipeBarrier<PIPE_V>();
      if(!oscar_official_finite::FiniteRows256(
          scratchBuf.Get<float>(),dense,scratch,count))error=2;
      Fence<HardEvent::S_V>();Fence<HardEvent::V_MTE3>();
      DataCopy(operands[2*qOffset+laneBegin*D],batch,count*D);
      Fence<HardEvent::MTE3_MTE2>();Fence<HardEvent::MTE3_V>();
    } else for(int32_t row=laneBegin;row<validEnd;++row) {"""),
    ("""    auto zeros=dequantBuf.Get<float>();
    Fence<HardEvent::MTE3_V>();
    for(int32_t row=validEnd;row<laneEnd;row+=kHalfKv) {
      const int32_t count=static_cast<int32_t>(Min64(kHalfKv,laneEnd-row));
      Duplicate(zeros,0.0F,count*D);Fence<HardEvent::V_MTE3>();
      auto rounded=naturalBuf.Get<bfloat16_t>();
      oscar_bf16::CastRne(rounded,zeros,count*D);Fence<HardEvent::V_MTE3>();""",
     """    Fence<HardEvent::MTE3_V>();
    for(int32_t row=validEnd;row<laneEnd;row+=kHalfKv) {
      const int32_t count=static_cast<int32_t>(Min64(kHalfKv,laneEnd-row));
      auto rounded=naturalBuf.Get<bfloat16_t>();
      Duplicate(rounded.ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),count*D);
      Fence<HardEvent::V_MTE3>();"""),
    ("""    // Invalid Q is still checked by unchanged LoadQueries and status logic.
    auto zeros=scoreBuf.Get<float>();
    Fence<HardEvent::MTE3_V>();
    Duplicate(zeros,0.0F,kHalfRows*kKvRows);Fence<HardEvent::V_MTE3>();
    for(int32_t block=0;block<kRowBlocks;++block)
      DataCopy(work[scoreOffset+(lane*kLaneRows+block*kHalfRows)*kKvRows],
          zeros,kHalfRows*kKvRows);""",
     """    // Softmax loads only real M rows. The inactive lane still
    // participates in all outer cross-core handshakes.
    const int32_t rows=static_cast<int32_t>(Max64(0,
        Min64(kLaneRows,qcount*(g.hq/g.hk)-lane*kLaneRows)));
    if(rows==0)return;
    auto zeros=scoreBuf.Get<float>();
    Fence<HardEvent::MTE3_V>();
    Duplicate(zeros,0.0F,rows*kKvRows);Fence<HardEvent::V_MTE3>();
    DataCopy(work[scoreOffset+lane*kLaneRows*kKvRows],zeros,rows*kKvRows);"""),
)

WINDOW = (
    ("""      Duplicate(batch.ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),rows*D);
      Fence<HardEvent::V_MTE2>();
      for(int32_t begin=0;begin<rows;) {
        if(tags.GetValue(begin)!=inpage+begin) {++begin;continue;}
        int32_t end=begin+1;
        while(end<rows && tags.GetValue(end)==inpage+end)++end;""",
     """      int32_t prefix=0;
      while(prefix<rows && tags.GetValue(prefix)==inpage+prefix)++prefix;
      if(prefix!=rows) {
        Duplicate(batch.ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),rows*D);
        Fence<HardEvent::V_MTE2>();
      }
      for(int32_t begin=0;begin<rows;) {
        int32_t end=prefix;
        if(begin!=0) {
          end=begin;
          while(end<rows && tags.GetValue(end)==inpage+end)++end;
        }
        if(begin==end) {++begin;continue;}"""),
    ("""      for(int32_t row=0;row<rows;++row) {
        if(tags.GetValue(row)!=inpage+row) {error=4;continue;}""",
     """      if(prefix==rows) {
        // No tag error can interleave with a finite failure in this run.
        // Cast consumed batch. Reuse it for at most 32 FP32 rows at a time.
        constexpr int32_t chunkRows=32;
        static_assert(kHalfKv*(D+16)*2>=chunkRows*D*4 && D==256,
            "window finite scratch exceeds dead BF16 staging");
        auto finiteWork=naturalBuf.Get<float>(chunkRows*D);
        for(int32_t base=0;base<rows;base+=chunkRows) {
          const int32_t count=static_cast<int32_t>(Min64(rows-base,chunkRows));
          if(!oscar_official_finite::FiniteRows256(
              check,dst[(j+base)*D],finiteWork,count))error=2;
          Fence<HardEvent::S_V>();
        }
      } else for(int32_t row=0;row<rows;++row) {
        if(tags.GetValue(row)!=inpage+row) {error=4;continue;}"""),
)

# Nonempty source0 always uses HistoryVectorTask. For sources 1/2, Cube
# uploads exactly TailColumns rows. Skip conversion/publication past that
# bound, but still initialize the entire final partial 16-row NZ block.
PRECISE = (
    ("""  __aicore__ void LoadPrecise(int64_t start,bool value) {
    auto dst=dequantBuf.Get<float>();auto src=qBf16Buf.Get<bfloat16_t>();
    Duplicate(dst,0.0F,kElements);PipeBarrier<PIPE_V>();
    if(kind==2) {
      const int32_t rows=static_cast<int32_t>(Max64(0,Min64(kHalfKv,kvend-start-lane*kHalfKv)));
      if(rows==0)return;
      const int64_t token=requestBegin+start+lane*kHalfKv-context;
      if(token<0 || token+rows>g.tokens) {error=1;return;}""",
     """  __aicore__ void LoadPrecise(int64_t start,bool value,int32_t publishRows) {
    auto dst=dequantBuf.Get<float>();auto src=qBf16Buf.Get<bfloat16_t>();
    if(kind==2) {
      const int32_t rows=static_cast<int32_t>(Max64(0,Min64(kHalfKv,kvend-start-lane*kHalfKv)));
      const int64_t token=requestBegin+start+lane*kHalfKv-context;
      if(rows==0 || token<0 || token+rows>g.tokens) {
        if(rows!=0)error=1;
        Duplicate(dst,0.0F,publishRows*D);PipeBarrier<PIPE_V>();
        return;
      }
      if(rows<publishRows)Duplicate(dst[rows*D],0.0F,(publishRows-rows)*D);"""),
    ("""      Duplicate(batch.ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),kElements);
      Fence<HardEvent::V_MTE2>();""",
     """      // The live range is fully overwritten and the cast reads only it.
      Fence<HardEvent::V_MTE2>();"""),
    ("""      Fence<HardEvent::MTE2_V>();Cast(dst,batch,RoundMode::CAST_NONE,kElements);""",
     """      Fence<HardEvent::MTE2_V>();Cast(dst,batch,RoundMode::CAST_NONE,rows*D);"""),
    ("""    if(kind==1) {LoadWindowRuns(start,value);return;}""",
     """    // Invalid physical mappings retain zero, including padded columns.
    Duplicate(dst,0.0F,publishRows*D);PipeBarrier<PIPE_V>();
    if(kind==1) {LoadWindowRuns(start,value);return;}"""),
    ("""  __aicore__ void PublishKv(bool value,int32_t subtile) {""",
     """  __aicore__ void PublishKv(bool value,int32_t subtile,int32_t publishRows) {"""),
    ("""    oscar_bf16::CastRne(rounded,src,kElements);Fence<HardEvent::V_MTE3>();
    DataCopy(operands[2*(value?vOffset:kOffset)+slot*D],rounded,kElements);""",
     """    oscar_bf16::CastRne(rounded,src,publishRows*D);Fence<HardEvent::V_MTE3>();
    DataCopy(operands[2*(value?vOffset:kOffset)+slot*D],rounded,publishRows*D);"""),
    ("""        // A live 64-row producer chunk initializes its entire tail.
        // TailColumns rounds only to16, so skipped chunks are unread.
        if(subStart+lane*kHalfKv>=kvend)continue;
        if(kind==0) {LoadPacked(subStart);Unpack(false);}
        else LoadPrecise(subStart,false);
        PublishKv(false,subtile);
        if(kind==0)Unpack(true);else LoadPrecise(subStart,true);
        PublishKv(true,subtile);""",
     """        // The lane starts on a multiple of 64, so the same local
        // 16-row rounding as TailColumns covers every row read by B1.
        if(subStart+lane*kHalfKv>=kvend)continue;
        const int32_t publishRows=static_cast<int32_t>(
            Min64(kHalfKv,TailColumns(start)-(subtile*2+lane)*kHalfKv));
        if(kind==0) {LoadPacked(subStart);Unpack(false);}
        else LoadPrecise(subStart,false,publishRows);
        PublishKv(false,subtile,publishRows);
        if(kind==0)Unpack(true);else LoadPrecise(subStart,true,publishRows);
        PublishKv(true,subtile,publishRows);"""),
)

HISTORY = (
    ("""    oscar_bf16::CastRne(rounded,dequantBuf.Get<float>(),kElements);""",
     """    // A fully masked lane has no live scale or code. Publish +0 for
    // the entire B1 footprint without unpacking or converting dummy rows.
    if(liveKvRows==0)
      Duplicate(rounded.ReinterpretCast<uint16_t>(),static_cast<uint16_t>(0),kElements);
    else oscar_bf16::CastRne(rounded,dequantBuf.Get<float>(),kElements);"""),
    ("      PipelineUnpack(packedInput,false);", "      if(liveKvRows)PipelineUnpack(packedInput,false);"),
    ("      PipelineUnpack(packedInput,true);", "      if(liveKvRows)PipelineUnpack(packedInput,true);"),
    ("""      Unpack(false);PipelinePublishKv(false,sub,0);
      Unpack(true);PipelinePublishKv(true,sub,0);""",
     """      if(liveKvRows)Unpack(false);
      PipelinePublishKv(false,sub,0);
      if(liveKvRows)Unpack(true);
      PipelinePublishKv(true,sub,0);"""),
)

GROUPS = (PREFETCH, QUERY, WINDOW, PRECISE, HISTORY)


def transform(source: str, *, groups=GROUPS, reverse: bool = False) -> str:
    edits = [edit for group in groups for edit in group]
    if reverse:
        edits.reverse()
    for old, new in edits:
        if reverse:
            old, new = new, old
        if source.count(old) != 1:
            raise ValueError(f"explore decode anchor drift: {old[:100]}")
        source = source.replace(old, new)
    return source
