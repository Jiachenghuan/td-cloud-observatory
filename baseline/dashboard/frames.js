/* Atomic image/overlay updates. Never leave an infinite loading indicator. */
class ResearchFrameLoader {
  constructor(options) { this.options=options; this.request=0; this.activeKey=null; this.cancel=null; this.busy=false; }
  load(key, overlay) {
    if(this.activeKey===key&&!this.busy){this.options.onOverlay(overlay);return Promise.resolve(true);}
    const request=++this.request;
    if(this.cancel)this.cancel();
    this.busy=true;
    this.options.onLoading();
    return new Promise(resolve=>{
      let image,timer,settled=false;
      const finish=()=>{clearTimeout(timer);if(image){image.onload=null;image.onerror=null;}this.cancel=null;this.busy=false;};
      const fail=reason=>{if(settled||request!==this.request)return;settled=true;finish();this.options.onError(reason);resolve(false);};
      this.cancel=()=>{if(settled)return;settled=true;clearTimeout(timer);if(image){image.onload=null;image.onerror=null;}resolve(false);};
      timer=setTimeout(()=>fail('图片加载超时'),this.options.timeoutMs??15000);
      try {
        image=this.options.createImage();
        image.onload=async()=>{
          try {
            if(image.decode)await image.decode();
            if(settled||request!==this.request)return;
            if(image.naturalWidth!==640||image.naturalHeight!==640){fail('图片尺寸或内容异常');return;}
            settled=true;finish();this.activeKey=key;
            this.options.onReady(image,overlay,key);resolve(true);
          } catch {fail('图片解码失败');}
        };
        image.onerror=()=>fail('图片未能读取');
        image.src=this.options.resolveSource(key);
      } catch {fail('图片数据不完整');}
    });
  }
}
if(typeof window!=='undefined')window.ResearchFrameLoader=ResearchFrameLoader;
if(typeof module!=='undefined')module.exports=ResearchFrameLoader;
