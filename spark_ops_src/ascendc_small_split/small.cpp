#include "kernel_operator.h"
using namespace AscendC;
__aicore__ inline uint32_t Pop(uint32_t x){x-=((x>>1)&0x55555555U);x=(x&0x33333333U)+((x>>2)&0x33333333U);x=(x+(x>>4))&0x0f0f0f0fU;return (x*0x01010101U)>>24;}
class Small {
public:
 TPipe pipe;TBuf<TPosition::VECCALC> srcb,sb,sortb,tmpb,indexb,offb,p0b,p1b,p2b,mb,lb,eb,cb;
 LocalTensor<float> src,s,sorted,tmp;LocalTensor<uint32_t> index,offset,p0,p1,p2,mask,compact;LocalTensor<uint8_t> lt,eq;
 __aicore__ inline void Init(){
  pipe.InitBuffer(srcb,3*512*4);pipe.InitBuffer(sb,512*4);pipe.InitBuffer(sortb,1024*4);pipe.InitBuffer(tmpb,1024*4);pipe.InitBuffer(indexb,512*4);pipe.InitBuffer(offb,512*4);pipe.InitBuffer(p0b,512*4);pipe.InitBuffer(p1b,512*4);pipe.InitBuffer(p2b,512*4);pipe.InitBuffer(mb,256);pipe.InitBuffer(lb,64);pipe.InitBuffer(eb,64);pipe.InitBuffer(cb,512*4);
  src=srcb.Get<float>();s=sb.Get<float>();sorted=sortb.Get<float>();tmp=tmpb.Get<float>();index=indexb.Get<uint32_t>();offset=offb.Get<uint32_t>();p0=p0b.Get<uint32_t>();p1=p1b.Get<uint32_t>();p2=p2b.Get<uint32_t>();mask=mb.Get<uint32_t>();compact=cb.Get<uint32_t>();lt=lb.Get<uint8_t>();eq=eb.Get<uint8_t>();
  ArithProgression(index.ReinterpretCast<int32_t>(),0,1,512);ArithProgression(p0.ReinterpretCast<int32_t>(),0,1,512);PipeBarrier<PIPE_ALL>();
 }
 __aicore__ inline void Split(LocalTensor<float> plane,LocalTensor<uint32_t> cur,LocalTensor<uint32_t> out,uint32_t n,uint32_t take){
  uint32_t padded=64;while(padded<n)padded*=2;Duplicate(s,float(-3.402823466e38F),padded);Muls(offset.ReinterpretCast<int32_t>(),cur.ReinterpretCast<int32_t>(),int32_t(4),n);PipeBarrier<PIPE_ALL>();Gather(s,plane,offset,0,n);PipeBarrier<PIPE_ALL>();Sort<float,true>(sorted,s,index,tmp,padded/32);PipeBarrier<PIPE_ALL>();SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);float cut=sorted.GetValue((n-take)*2);
  Gather(s,plane,offset,0,n);PipeBarrier<PIPE_ALL>();CompareScalar(lt,s,cut,CMPMODE::LT,n);CompareScalar(eq,s,cut,CMPMODE::EQ,n);PipeBarrier<PIPE_ALL>();auto lower=lt.ReinterpretCast<uint32_t>();auto equal=eq.ReinterpretCast<uint32_t>();uint32_t count=0;for(uint32_t j=0;j<n/32;++j)count+=Pop(lower.GetValue(j));uint32_t need=take-count;
  for(uint32_t j=0;j<n/32;++j){uint32_t e=equal.GetValue(j),ec=Pop(e),sel=0;if(ec<=need){sel=e;need-=ec;}else{for(uint32_t i=0;i<need;++i){uint32_t bit=e&(~e+1);sel|=bit;e-=bit;}need=0;}mask.SetValue((j/2)*8+j%2,lower.GetValue(j)|sel);}PipeBarrier<PIPE_ALL>();GatherMaskParams params{1,static_cast<uint16_t>(n/64),8,1};uint64_t countOut=0;
  GatherMask(compact,cur,mask,false,0,params,countOut);PipeBarrier<PIPE_ALL>();DataCopy(out,compact,take);PipeBarrier<PIPE_ALL>();for(uint32_t j=0;j<n/32;++j)mask.SetValue((j/2)*8+j%2,~mask.GetValue((j/2)*8+j%2));PipeBarrier<PIPE_ALL>();GatherMask(compact,cur,mask,false,0,params,countOut);PipeBarrier<PIPE_ALL>();DataCopy(out[take],compact,n-take);PipeBarrier<PIPE_ALL>();
 }
};
extern "C" __global__ __aicore__ void spark_small_split_v1(GM_ADDR scores,GM_ADDR output,uint32_t rows,uint32_t n,uint32_t rootTake,uint32_t leftTake,uint32_t rightTake){
 KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);Small k;k.Init();GlobalTensor<float> sg;GlobalTensor<uint32_t> og;sg.SetGlobalBuffer((__gm__ float*)scores);og.SetGlobalBuffer((__gm__ uint32_t*)output);
 for(uint32_t row=GetBlockIdx();row<rows;row+=GetBlockNum()){
  for(uint32_t j=0;j<3;++j)DataCopy(k.src[j*512],sg[(uint64_t(row)*3+j)*n],n);PipeBarrier<PIPE_ALL>();
  k.Split(k.src,k.p0,k.p1,n,rootTake);k.Split(k.src[512],k.p1,k.p2,rootTake,leftTake);k.Split(k.src[1024],k.p1[rootTake],k.p2[rootTake],n-rootTake,rightTake);DataCopy(og[uint64_t(row)*n],k.p2,n);PipeBarrier<PIPE_ALL>();
 }
}
