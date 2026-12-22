// Forward pass of the 4-layer BF16 Llama checkpoint. Float32 accumulations in this page.
// Format accepts unsigned decimal text. Inputs are never converted to whole numbers.
const cfg=model.config, H=cfg.hidden_size, HD=cfg.head_dim;
function argmax(a) {
  let k=0;
  for(let i=1;i<a.length;i++) if(a[i]>a[k]) k=i;
  return k;
}
const params={};
for(const [name,[shape,index,values]] of Object.entries(model.w)) {
  const [m,n]=shape;
  if(n===undefined) {
    const data=new Float32Array(m);
    for(let i=0;i<index.length;i++) data[index[i]]=values[i];
    params[name]=data;
  } else {
    const col=index.map(x=>x%n), row=index.map(x=>Math.floor(x/n));
    params[name]={m,n,col,row,values};
  }
}
function linear(x,k,perturb=false) {
  const {m,n,col,row,values}=params[k], out=new Float32Array(m);
  for(let i=0;i<values.length;i++) {
    let c=col[i];
    if(perturb && c>=16 && c<316) c=16+(c-16+37)%300;
    out[row[i]]+=values[i]*x[c];
  }
  return out;
}
function norm(x,k) {
  let s=0; for(let j=0;j<H;j++)s+=x[j]*x[j];
  const inv=1/Math.sqrt(s/H+cfg.rms_norm_eps), a=params[k], out=new Float32Array(H);
  for(let j=0;j<H;j++)out[j]=a[j]*x[j]*inv;
  return out;
}
function rotate(a,t) {
  for(let r=0;r<H;r+=HD) for(let j=0;j<HD/2;j++){
    const angle=t*Math.pow(cfg.rope_theta,-2*j/HD);
    const f=r+j, g=f+HD/2, x=a[f],y=a[g], c=Math.cos(angle),s=Math.sin(angle);
    a[f]=c*x-s*y; a[g]=s*x+c*y;
  }
  return a;
}
function residual(x,y) {
  for(let j=0;j<x.length;j++) x[j]+=y[j];
}
function block(x,l,perturb) {
  let root='layers.'+l+'.', a=root+'self_attn.', ff=root+'mlp.';
  const h=x.map(v=>norm(v,root+'input_layernorm.weight'));
  const keys=h.map((v,t)=>rotate(linear(v,a+'k_proj.weight'),t));
  const values=h.map(v=>linear(v,a+'v_proj.weight'));
  const trace=[];
  for(let t=0;t<x.length;t++) {
    const q=rotate(linear(h[t],a+'q_proj.weight'),t);
    const val=new Float32Array(H);
    for(let r=0;r<H;r+=HD) {
      // The released checkpoint has two heads. One has a zero value projection.
      if(r===0)continue;
      let s=new Float32Array(t+1),peak=-Infinity;
      for(let j=0;j<=t;j++) {
        let v=0;
        for(let i=r;i<r+HD;i++)v+=q[i]*keys[j][i];
        s[j]=v/Math.sqrt(HD); peak=Math.max(peak,s[j]);
      }
      let total=0;
      for(let j=0;j<=t;j++){s[j]=Math.exp(s[j]-peak);total+=s[j];}
      for(let j=0;j<=t;j++){
        const w=s[j]/total;
        if(w<1e-12)continue;
        for(let i=r;i<r+HD;i++) val[i]+=w*values[j][i];
      }
      trace.push(argmax(s));
    }
    residual(x[t],linear(val,a+'o_proj.weight'));
    const z=norm(x[t],root+'post_attention_layernorm.weight');
    const up=linear(z,ff+'up_proj.weight'), g=linear(z,ff+'gate_proj.weight');
    for(let i=0;i<up.length;i++)up[i]*=g[i]/(1+Math.exp(-g[i]));
    residual(x[t],linear(up,ff+'down_proj.weight',perturb && l===0));
  }
  return trace;
}
const embed=Array.from({length:cfg.vocab_size},()=>new Float32Array(H));
const em=params['embed_tokens.weight'];
for(let i=0;i<em.row.length;i++)embed[em.row[i]][em.col[i]]=em.values[i];
function forward(a,o,b,perturb=false) {
  const md=cfg.column_format, v=md.old_vocab, op=md.ops.indexOf(o);
  const width=Math.max(a.length,b.length);
  const left=a.padStart(width,'0'), right=md.repeat[o]?b.repeat(width):b.padStart(width,'0');
  const ids=[v,v+40];
  for(let j=width-1;j>=0;j--)ids.push(v+Number(left[j]),v+10+op*10+Number(right[j]));
  ids.push(v,v+41);
  const x=ids.map(t=>embed[t].slice());
  const traces=[];
  for(let i=0;i<cfg.num_hidden_layers;i++) traces.push(block(x,i,perturb));
  let out=[],rows=[];
  for(let j=3;j<ids.length;j+=2){
    let h=norm(x[j],'norm.weight'), logits=linear(h,'embed_tokens.weight');
    const best=argmax(logits),d=md.digits.indexOf(best);
    out.push(d>=0?String(d):'?');
    const source=traces[2][traces[3][j]], origin=(source-1)/2;
    const pos=(j-3)/2;
    rows.push({pos,left:left[width-pos-1]??'·',right:right[width-pos-1]??'·',
      origin,digit:out[out.length-1],z:Array.from(logits.slice(0,10))});
  }
  return {answer:out.reverse().join('').replace(/^0+(?=.)/,''),rows};
}
