/* Only materialize the frames being viewed. Keep long base64 out of img.src. */
class EmbeddedFrameStore {
  constructor(frames, options={}) {this.frames=frames;this.cache=new Map();this.limit=options.limit??21;this.makeUrl=options.makeUrl??(bytes=>URL.createObjectURL(new Blob([bytes],{type:'image/jpeg'})));this.revoke=options.revoke??(url=>URL.revokeObjectURL(url));}
  resolve(key) {
    if(this.cache.has(key)){const value=this.cache.get(key);this.cache.delete(key);this.cache.set(key,value);return value;}
    const encoded=this.frames[key];if(!encoded)throw new Error('Missing embedded frame');
    const raw=atob(encoded.includes(',')?encoded.slice(encoded.indexOf(',')+1):encoded);
    const bytes=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
    const url=this.makeUrl(bytes);this.cache.set(key,url);
    while(this.cache.size>this.limit){const oldest=this.cache.keys().next().value;this.revoke(this.cache.get(oldest));this.cache.delete(oldest);}
    return url;
  }
  clear(){for(const url of this.cache.values())this.revoke(url);this.cache.clear();}
}
if(typeof window!=='undefined')window.EmbeddedFrameStore=EmbeddedFrameStore;
if(typeof module!=='undefined')module.exports=EmbeddedFrameStore;
