"""Event profiler for a disposable, single-request server copy."""
import functools,json,time,torch


def install():
    import dual_die
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline as Pipeline
    if getattr(Pipeline, "_h3_trace", False):
        return
    Pipeline._h3_trace=True
    entries=[]
    def event():
        e=torch.npu.Event(enable_timing=True)
        e.record()
        return e
    def track(owner,attr,name):
        old=getattr(owner,attr)
        @functools.wraps(old)
        def call(*args,**kwargs):
            a=event()
            y=old(*args,**kwargs)
            entries.append((name,a,event()))
            return y
        setattr(owner,attr,call)
    layout=dual_die.ensure_layout
    def configure(obj):
        layout(obj)
        if getattr(obj,'_timed8',False):return
        obj._timed8=True
        track(obj.transformer,'forward','steps')
        for i,b in enumerate(obj.transformer.blocks):
            track(b,'forward','blocks')
            if i%5!=2:continue
            track(b.attn,'_project_qkv','qkv_norm_rope')
            track(b.attn,'_run_packed_attention','attention')
            track(b.attn.out_proj,'forward','attn_out_tp')
            track(b.mlp.fc1,'forward','mlp_up')
            track(b.mlp.act_fn,'forward','swiglu')
            track(b.mlp.fc2,'forward','mlp_down_tp')
            track(b,'forward','sample_blocks')
    dual_die.ensure_layout=configure
    track(Pipeline,'_encode_text','encode')
    track(Pipeline,'_denoise','denoise')
    native=Pipeline.forward
    @functools.wraps(native)
    def forward(self,*args,**kw):
        if not getattr(self,'_vae_timed8',False):
            track(self.vae,'decode_latent','vae')
            self._vae_timed8=True
        entries.clear()
        t0=time.time_ns()
        a=event()
        y=native(self,*args,**kw)
        b=event()
        b.synchronize()
        t1=time.time_ns()
        vals={}
        for name,start,end in entries:
            vals.setdefault(name,[]).append(start.elapsed_time(end))
        data=dict(rank=self._dit_rank,start_ns=t0,end_ns=t1,total=a.elapsed_time(b),
                  ms={k:round(sum(v),4) for k,v in vals.items()},
                  count={k:len(v) for k,v in vals.items()},steps=vals.get('steps',[]),
                  start_denoise=next((a.elapsed_time(start) for name,start,end in entries if name=='denoise'),None))
        print('[TRACE8] '+json.dumps(data),flush=True)
        return y
    Pipeline.forward=forward
