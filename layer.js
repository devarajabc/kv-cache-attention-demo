// Toy model, number formatting and step panels shared by prefill.html and decode.html.
// attention.html draws its own Q, K, V from the same seed: keep the draw order below.
const D=10,DFF=16,VOCAB=16,TMAX=10,EPS=1e-5;
const H=D; // one head: head dimension H = D
let TQ=0; // rows of T in the current panel (set in build)
function rng(seed){return()=>{seed=seed+0x6D2B79F5|0;let t=Math.imul(seed^seed>>>15,1|seed);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296}}
const r=rng(20261217);
const pick=a=>a[Math.floor(r()*a.length)];
const gen=(n,m,vals)=>Array.from({length:n},()=>Array.from({length:m},()=>pick(vals)));
const E=gen(VOCAB,D,[0,1]);
const W={Q:gen(D,D,[-1,0,0,1]),K:gen(D,D,[-1,0,0,1]),V:gen(D,D,[-1,0,0,1])};
const WO=gen(D,D,[-1,0,0,0,1]).map(rw=>rw.map(v=>v*0.5));
const G1=gen(1,D,[0.5,1,1.5])[0],G2=gen(1,D,[0.5,1,1.5])[0];
const WG=gen(D,DFF,[-1,0,0,1]),WU=gen(D,DFF,[-1,0,0,1]);
const WD=gen(DFF,D,[-1,0,0,0,1]).map(rw=>rw.map(v=>v*0.5));
const G3=gen(1,D,[0.5,1,1.5])[0];
const WL=gen(D,VOCAB,[-1,0,0,1]);
const IDS=[3,7,1,5,2,8,4,12,10,14];
const X=IDS.map(i=>E[i]);
const mm=(a,B)=>B[0].map((_,j)=>a.reduce((s,v,k)=>s+v*B[k][j],0));
const dot=(a,b)=>a.reduce((s,v,k)=>s+v*b[k],0);
const sumsq=v=>v.reduce((s,x)=>s+x*x,0);
const rmsOf=v=>Math.sqrt(sumsq(v)/v.length+EPS);
const norm=(v,g)=>{const q=rmsOf(v);return v.map((x,i)=>x/q*g[i])};
const silu=z=>z/(1+Math.exp(-z));
const A=X.map(x=>norm(x,G1));
const M={Q:A.map(a=>mm(a,W.Q)),K:A.map(a=>mm(a,W.K)),V:A.map(a=>mm(a,W.V))};
const SC=Math.sqrt(H);
function row(i){const s=[];for(let j=0;j<=i;j++)s.push(dot(M.Q[i],M.K[j])/SC);
 const mx=Math.max(...s),e=s.map(x=>Math.exp(x-mx)),z=e.reduce((a,b)=>a+b,0),p=e.map(x=>x/z);
 const o=Array(D).fill(0);p.forEach((w,j)=>M.V[j].forEach((v,k)=>o[k]+=w*v));
 const d=mm(o,WO),h=X[i].map((v,k)=>v+d[k]);
 const m=norm(h,G2),g=mm(m,WG),u=mm(m,WU),sg=g.map(silu),sw=sg.map((v,k)=>v*u[k]),dn=mm(sw,WD),xn=h.map((v,k)=>v+dn[k]);
 const fn=norm(xn,G3),lg=mm(fn,WL),lmx=Math.max(...lg),le=lg.map(v=>Math.exp(v-lmx)),lz=le.reduce((a,b)=>a+b,0),pr=le.map(v=>v/lz),arg=pr.indexOf(Math.max(...pr));
 return{s,p,o,d,h,m,g,u,sg,sw,dn,xn,fn,lg,pr,arg}}
const R=X.map((_,i)=>row(i));
const f=v=>{let s=(Math.round(v*100)/100).toFixed(2);return s==='-0.00'?'0.00':s};
const fi=v=>{v=Math.round(v*100)/100;if(Object.is(v,-0))v=0;return Number.isInteger(v)?String(v):v.toFixed(2)};
const pm=v=>{const t=fi(v);return t[0]==='-'?'('+t+')':t};
const c=(cls,txt,w)=>'<div class="cell '+cls+'" style="width:'+w+'px">'+txt+'</div>';
const isInt=A=>A.every(rw=>rw.every(v=>Number.isInteger(v)));
function mtab(title,Am,rl,clsFn){const n=Am[0].length,w=isInt(Am)?22:38;
 let h='<div class="col"><div class="ch">'+title+'</div><div class="sg" style="grid-template-columns:'+(rl?'30px ':'')+'repeat('+n+','+w+'px)">';
 Am.forEach((rw,i)=>{if(rl)h+='<div class="ch" style="font-size:11px">'+rl[i]+'</div>';const k=clsFn(i);rw.forEach(v=>h+=c(k,k==='skip'?'':fi(v),w))});return h+'</div></div>'}
const lab=(p,t)=>[...Array(t).keys()].map(i=>p+i);
const op=s=>'<div class="op">'+s+'</div>';
const wt=()=>'w';
const vecs=v=>'['+v.map(f).join(', ')+']';
const DESC={
0:'The token embedding table (emb [V, D]) is a model weight with one row per vocabulary id. Looking up the token ids gives X [T, D], the input hidden states of layer 1, one row per token. Only layer 1 starts from the embedding; every later layer starts from the previous layer\'s output.',
1:'Before attention, each row of X goes through root mean square normalization (RMSNorm, called input_layernorm in Llama; the book writes a generic norm): divide the row by its root mean square √(mean(x²) + ε), where x is that row, then multiply element-wise by the learned RMSNorm weight γ₁ [D]. Unlike LayerNorm it does not subtract the mean and has no bias. The projections use the normalized a; the original X is kept for the residual connection.',
2:'The query, key and value projection weights (W_Q [D, N, H] and W_K, W_V [D, K, H] in the book; [D, H] here because N = K = 1) are learned model weights of this layer. Multiplying the normalized input a by each one gives the queries Q, keys K and values V, each [T, H]. Attention then reads K and V as [S, H]: without a cache that is all S = T rows just computed, with a cache it is the key/value cache. In Llama, rotary position embedding (RoPE) would now be applied to Q and K; this page leaves it out.',
'2b':'The KV cache keeps the keys and values of every earlier token of this layer, so they are never recomputed. Reusing them is exact because K_j and V_j depend only on tokens 0 to j (in layer 1 on token j alone, so the mask is not involved; in deeper layers through the causal attention of earlier layers), the weights are fixed during inference, and token j keeps its position j (RoPE, left out here, uses it). So a new token never changes them: the key a_j·W_K and value a_j·W_V stay the same. The new token\'s key and value are appended as one new row of the key cache and the value cache (in a full model: once per layer and per KV head; in Llama the cached key is the one after RoPE). In the book the whole cache is an array of shape [2, S, L, K, H]: key and value, S positions, L layers, K key/value heads, head dimension H. For one layer and one head (L = K = 1) this page shows the key cache as [S, H] and the value cache as [S, H]. Queries are not cached, because no later step needs an old query. Attention in step 3 reads all rows, including the one just written.',
3:'The attention scores Z = Q·Kᵀ/√H [T, S] are the dot products of each query with every key, scaled by 1/√H; in the KV cache panel the keys are all rows of the key cache written in step 2b. The causal mask hides later tokens: in score row i, the columns j > i. With a cache the single new query (T = 1) is the last token, so the mask hides nothing; it matters when T > 1 (prefill, or recomputing without a cache). Row-wise softmax turns each row of scores into attention weights P = softmax(Z + causal mask) [T, S] that sum to 1; a masked score counts as −∞ and gets weight 0. (The book\'s text has no single letter for the scores: L, then S in its attention FLOPs table, O in Question 4. This page calls them Z so that S only means the key/value length.)',
4:'The attention output O [T, H] of each token is the sum of all value vectors, each multiplied by that token\'s attention weight for it; in the KV cache panel the value vectors are all rows of the value cache written in step 2b. Attention (steps 3 and 4) is the only part of the layer where a token uses information from other tokens.',
5:'The output projection weight (W_O, called o_proj in Llama; [N, H, D] in the book, [H, D] here) maps the attention output back to the model dimension D. The first residual connection adds the result to the layer input X (not to the normalized a). The result h [T, D] is the hidden state after the attention sublayer; it goes into the MLP sublayer of the same layer.',
6:'The MLP sublayer has its own RMSNorm (post_attention_layernorm) with its own learned weight γ₂. Each row of h is normalized into m; h itself is kept for the second residual connection.',
7:'Llama uses a SwiGLU MLP, which the book calls a gating einsum: σ(A_in1) * A_in2, then ·W_Out, with σ = SiLU here; on this page A_in1 = g = m·W_In1 and A_in2 = u = m·W_In2. The first input weight W_In1 (the gate projection, gate_proj) and the second input weight W_In2 (the up projection, up_proj) map m from D = 10 to the hidden dimension F = 16. SiLU is applied to the gate, the result is multiplied element-wise by the up projection, and the output weight W_Out (the down projection, down_proj) maps it back to D. Each token is processed on its own: the MLP never looks at other tokens and never touches the KV cache.',
8:'The second residual connection adds the MLP output to h. The result X⁽²⁾ is the output of layer 1. In a full model it is the input of layer 2, which repeats steps 1 to 8 with its own weights and its own KV cache. The old tokens\' outputs are used for one thing only: the next layer computes their K and V from them. With a cache every later layer already holds those, so the old tokens\' steps 4 to 8 are not needed in any layer, and the cache saves their work in every layer, not only the K and V projections of layer 1. Without a cache they are needed: each layer recomputes all rows. This page has only one layer, so the next two steps treat layer 1 as the last layer: X⁽²⁾ is the diagram\'s X⁽ᴸ⁺¹⁾.',
9:'After the last layer, Llama applies one more RMSNorm (model.norm) with its own learned weight γ_f. To choose the next token only the last position is needed, so only the newest token\'s row is normalized here; the rows of earlier tokens are not used.',
10:'The unembedding weight (W_unembed [D, V], the language-model head, called lm_head in Llama) maps the normalized vector from D = 10 to one score per vocabulary id (V = 16). These scores are the logits. Softmax turns them into probabilities, and the sampler picks the next token id from them; this page uses greedy choice (the id with the highest probability). This is the only place in the model where a vector becomes a token. The weights here are random, so the chosen id carries no meaning, and the ids on the slider are fixed in advance rather than taken from this prediction.'};
// prefill wording, only where it differs from DESC
const DESC_PF={
2:'The query, key and value projection weights (W_Q [D, N, H] and W_K, W_V [D, K, H] in the book; [D, H] here because N = K = 1) are learned model weights of this layer. Multiplying the normalized input a by each one gives the queries Q, keys K and values V, each [T, H]. In prefill T = S, so one matrix multiplication per weight produces the rows of all prompt tokens at once. In Llama, rotary position embedding (RoPE) would now be applied to Q and K; this page leaves it out.',
'2b':'This is where the KV cache comes from. The keys and values of all prompt tokens are written in one go, as rows 0 to S−1 of this layer\'s key cache [S, H] and value cache [S, H]. This pass does not need the cache itself: steps 3 and 4 use the K and V just computed. (Some systems write first and let the attention kernel read them back from the cache; the values are the same.) The rows are saved for decode, which can reuse them in every later step because K_j and V_j depend only on tokens 0 to j, so tokens added later never change them. Queries are not cached: row j of Q is only used to compute row j of the attention output, which happens in this same pass. In the book the whole cache is an array of shape [2, S, L, K, H]: key and value, S positions, L layers, K key/value heads, head dimension H; this page shows one layer and one head.',
3:'The attention scores Z = Q·Kᵀ/√H [T, S] are the dot products of each query with every key, scaled by 1/√H. In prefill this is a full S×S grid. All prompt tokens are processed together, so the keys of later tokens are already there; the causal mask hides them: in score row i, the columns j > i. Token i therefore sees only tokens 0 to i, exactly as if the tokens had arrived one at a time. Row-wise softmax turns each row of scores into attention weights P = softmax(Z + causal mask) [T, S] that sum to 1; a masked score counts as −∞ and gets weight 0. (The book has no single letter for the scores; this page calls them Z so that S only means the key/value length.)',
4:'The attention output O [T, H] of each token is the sum of the value vectors, each multiplied by that token\'s attention weight for it. Attention (steps 3 and 4) is the only part of the layer where a token uses information from other tokens.',
8:'The second residual connection adds the MLP output to h. The result X⁽²⁾ is the output of layer 1. In a full model it is the input of layer 2, which repeats steps 1 to 8 with its own weights and fills its own KV cache. That is why all S rows go through steps 4 to 8: the next layer needs every row to compute its K and V. In the last layer only the last row\'s output is used; the page still shows all rows, as in every other layer. This page has only one layer, so the next two steps treat layer 1 as the last layer: X⁽²⁾ is the diagram\'s X⁽ᴸ⁺¹⁾.',
9:'After the last layer, Llama applies one more RMSNorm (model.norm) with its own learned weight γ_f. The first new token comes after the last prompt token, so only the last row is needed here. The other rows would predict tokens that the prompt already contains; their logits are computed only when a caller asks for them. (Many systems still normalize all rows and pick the last one just before the LM head.)',
10:'The unembedding weight (W_unembed [D, V], the language-model head, called lm_head in Llama) maps the normalized vector from D = 10 to one score per vocabulary id (V = 16). These scores are the logits. Softmax turns them into probabilities, and the sampler picks the next token id from them; this page uses greedy choice (the id with the highest probability). This is the only place in the model where a vector becomes a token. The result is the first new token, and prefill is finished. The weights here are random, so the chosen id carries no meaning, and the ids on the slider are fixed in advance rather than taken from this prediction.'};
const NAME={0:'Embedding lookup',1:'Input RMSNorm',2:'Query, key, value projections','2b':'Write to KV cache',3:'Attention scores and weights',4:'Attention output',5:'Output projection and first residual add',6:'Post-attention RMSNorm',7:'MLP (SwiGLU)',8:'Second residual add',9:'Final RMSNorm',10:'Unembedding (LM head) and next-token choice'}; // same names as the diagram, the contents list and the README
const BOX={0:'emb',1:'norm1',2:'proj','2b':'kv',3:'attn',4:'attn',5:'wo',6:'mlp',7:'mlp',8:'add2',9:'head',10:'head',ov:'attn'}; // step -> diagram box
let KV=false,PF=false,NT=1; // panel being built (set in build)
const head=(i,name,fm,tag)=>'<div class="sh"><span class="nm">'+name+'</span>'+(fm?'<span class="fm">'+fm+'</span>':'')+'<span class="tag">'+(PF?'prefill: ':KV?'KV cache: ':'no cache: ')+tag+'</span><a class="top" href="#dg-'+BOX[i]+'">↑ diagram</a>'+(PF?'<a class="top" href="decode.html?s='+(NT+1)+'#b-s'+i+'">same step in decode →</a>':'<a class="top" href="#'+(KV?'a':'b')+'-s'+(i==='2b'?2:i)+'">'+(i==='2b'?'↑ step 2 without cache':KV?'↑ same step without cache':'↓ same step with cache')+'</a>')+'</div>';
const sec=(i,fm,tag)=>'<div class="sec" data-step="'+i+'">'+head(i,i+'. '+NAME[i],fm,tag)+'<div class="desc">'+(PF&&DESC_PF[i]||DESC[i])+'</div>';
const OPEN=new Set();
const det=(key,label,html)=>'<details data-k="'+key+'"'+(OPEN.has(key)?' open':'')+'><summary>'+label+'</summary><div class="note">'+html+'</div></details>';
const cols=n=>[...Array(n).keys()];

function emb(t,fn){
 const used={};for(let i=0;i<t;i++){const z=fn(i);if(z!=='skip')used[IDS[i]]=z}
 return '<div class="note" style="margin:0 0 6px">ids = ['+(KV?IDS.slice(t-1,t):IDS.slice(0,t)).join(', ')+']</div><div class="rowflex">'+
 mtab('Token embedding table emb [V, D] ('+VOCAB+'×'+D+', weight)',E,cols(VOCAB).map(v=>'id'+v),v=>used[v]||'w')+
 '<div class="op" style="margin-top:60px">→</div>'+mtab('Layer-1 input hidden states X = X⁽¹⁾ = emb[ids] [T, D] ('+TQ+'×'+D+')',X.slice(0,t),lab('X',t),fn)+'</div>'}

function normBlock(t,fn,IN,OUT,G,inN,outN,gN,gName,rowsN='T'){const L=t-1,v=IN[L],q=rmsOf(v);
 const body='<div class="rowflex">'+mtab('RMSNorm weight '+gN+' [D] ('+gName+', '+D+')',[G],null,wt)+'</div>'+
 '<div class="rowflex">'+mtab(inN+' ['+rowsN+', D] ('+TQ+'×'+D+')',IN.slice(0,t),lab(inN,t),fn)+op('→')+
 mtab('rms('+inN+') ['+rowsN+', 1] ('+TQ+'×1)',IN.slice(0,t).map(x=>[rmsOf(x)]),null,fn)+op('→')+
 mtab(outN+' = '+inN+' / rms · '+gN+' ['+rowsN+', D] ('+TQ+'×'+D+')',OUT.slice(0,t),lab(outN,t),fn)+'</div>';
 const nt='<div class="note">rms('+inN+L+') = √( Σ '+inN+L+'[k]² / '+D+' + ε ) = √( '+f(sumsq(v))+' / '+D+' + 0.00001 ) = '+f(q)+
 '<br>'+outN+L+'[0] = '+inN+L+'[0] / rms · '+gN+'[0] = '+pm(v[0])+' / '+f(q)+' · '+pm(G[0])+' = '+f(OUT[L][0])+'</div>';
 const full='Σ '+inN+L+'[k]² = '+v.map(x=>pm(+f(x))+'²').join(' + ')+' = '+f(sumsq(v))+'<br>rms = √('+f(sumsq(v))+' / '+D+' + 0.00001) = '+f(q)+'<br><br>'+
 cols(D).map(j=>outN+L+'['+j+'] = '+pm(+f(v[j]))+' / '+f(q)+' · '+pm(G[j])+' = '+f(OUT[L][j])).join('<br>')+'<br><b>'+outN+L+' = '+vecs(OUT[L])+'</b>';
 return {body:body+nt,full}}

function qkv(t,qf,kvf){let h='';const NAME={Q:['Query projection weight','Queries'],K:['Key projection weight','Keys'],V:['Value projection weight','Values']};
 ['Q','K','V'].forEach(n=>{const fn=n==='Q'?qf:kvf;h+='<div class="rowflex">'+
  mtab(NAME[n][0]+' W_'+n+' [D, H] ('+D+'×'+D+')',W[n],null,wt)+op('→')+
  mtab(NAME[n][1]+' '+n+' = a·W_'+n+' [T, H] ('+TQ+'×'+D+')'+(KV&&t>1&&n!=='Q'?'; older rows are read from the cache':''),M[n].slice(0,t),lab(n,t),fn)+'</div>'});
 const L=t-1;
 return h+'<div class="note">'+['Q','K','V'].map(n=>n+L+'[0] = Σ_k a'+L+'[k]·W_'+n+'[k][0] = '+A[L].map((v,k)=>pm(+f(v))+'·'+pm(W[n][k][0])).join(' + ')+' = '+f(M[n][L][0])).join('<br>')+'<br>(open the section below to see all '+D+' columns)</div>'}
function fullQKV(L){return ['Q','K','V'].map(n=>cols(D).map(j=>n+L+'['+j+'] = '+A[L].map((v,k)=>pm(+f(v))+'·'+pm(W[n][k][j])).join(' + ')+' = '+f(M[n][L][j])).join('<br>')+'<br><b>'+n+L+' = '+vecs(M[n][L])+'</b>').join('<br><br>')}

function cacheW(t){const L=t-1,cl=i=>PF||i===L?'new':'cache';
 return '<div class="rowflex">'+mtab('Key cache after write [S, H] ('+t+'×'+D+')',M.K.slice(0,t),lab('K',t),cl)+mtab('Value cache after write [S, H] ('+t+'×'+D+')',M.V.slice(0,t),lab('V',t),cl)+'</div>'+
 '<div class="note">'+(PF?'key_cache[rows 0 to '+L+'] ← K, all '+t+(t===1?' row':' rows')+'<br>value_cache[rows 0 to '+L+'] ← V, all '+t+(t===1?' row':' rows')+'<br>':'key_cache[row '+L+'] ← K'+L+' = '+vecs(M.K[L])+'<br>value_cache[row '+L+'] ← V'+L+' = '+vecs(M.V[L])+'<br>')+
 'The cache now holds S = '+t+' rows × H = '+D+' values × 2 (key and value) = '+(t*D*2)+' numbers for this layer and head.</div>'+
 '<div class="desc" style="margin-top:6px">In real systems: SGLang writes with <code>set_kv_buffer(...)</code>, called from the attention backend before or after the attention kernel, depending on the path; vLLM writes with its <code>reshape_and_cache</code> kernels (<code>reshape_and_cache_flash</code> for the FlashAttention backend) into the blocks of its paged KV cache.</div>'}

function sgridS(t,fn){const w=64;let h='<div class="col"><div class="ch">Attention scores Z = Q·Kᵀ/√H [T, S] ('+TQ+'×'+t+') (row i = Z'+'i, cell = Zi[j] = Qi·Kj/√H)</div><div class="sg" style="grid-template-columns:70px repeat('+t+','+w+'px)"><div></div>';
 for(let j=0;j<t;j++)h+='<div class="ch" style="text-align:center;font-size:11px">col '+j+' (K'+j+')</div>';
 for(let i=0;i<t;i++){h+='<div class="ch" style="font-size:11px">row Z'+i+' (Q'+i+')</div>';for(let j=0;j<t;j++){const k=fn(i,j);
  h+='<div class="cell '+k+'" style="width:'+w+'px;height:32px;flex-direction:column;line-height:1.1">'+(k==='skip'?'<span style="font-size:9.5px">Z'+i+'['+j+']</span>':k==='mask'?'<span style="font-size:9.5px">Z'+i+'['+j+']</span>−∞':'<span style="font-size:9.5px;opacity:.75">Z'+i+'['+j+']</span>'+f(R[i].s[j]))+'</div>'}}
 return h+'</div></div>'}
const status=rows=>'<div class="status">'+rows.map(([cls,lab,txt])=>'<div><span class="cell '+cls+'"></span><span><b>'+lab+'</b> '+txt+'</span></div>').join('')+'</div>';
function pgrid(t,fn){let h='<div class="col"><div class="ch">Attention weights P = softmax(Z + causal mask) [T, S] ('+TQ+'×'+t+'), row by row</div><div class="sg" style="grid-template-columns:30px repeat('+t+',42px)"><div></div>';
 for(let j=0;j<t;j++)h+='<div class="ch" style="text-align:center;font-size:11px">col '+j+'</div>';
 for(let i=0;i<t;i++){h+='<div class="ch" style="font-size:11px">P'+i+'</div>';for(let j=0;j<t;j++){const k=fn(i,j);h+=c(k,k==='mask'||k==='skip'?'':f(R[i].p[j]),42)}}return h+'</div></div>'}
function sline(i){const q=M.Q[i],k0=M.K[0];
 return 'Z'+i+'[0]·√H = Q'+i+'·K0 = Σ_d Q'+i+'[d]·K0[d] = '+q.map((v,d)=>pm(+f(v))+'·'+pm(+f(k0[d]))).join(' + ')+' = '+f(dot(q,k0))+
 '<br>Z'+i+' = Q'+i+'·Kᵀ/√H (H = '+H+') = '+vecs(R[i].s)+'<br>softmax → P'+i+' = '+vecs(R[i].p)}
function fullS(L){return R[L].s.map((sv,j)=>'Z'+L+'['+j+']·√H = Q'+L+'·K'+j+' = '+M.Q[L].map((v,d)=>pm(+f(v))+'·'+pm(+f(M.K[j][d]))).join(' + ')+' = '+f(dot(M.Q[L],M.K[j]))+'   → ÷√H = ÷√'+H+' = '+f(sv)).join('<br>')+
 '<br><b>Z'+L+' = '+vecs(R[L].s)+'</b><br><b>P'+L+' = softmax(Z'+L+') = '+vecs(R[L].p)+'</b>'}

function oline(i){const r0=R[i];
 return 'O'+i+' = '+r0.p.map((w,j)=>f(w)+'·V'+j).join(' + ')+'<br>O'+i+'[0] = '+r0.p.map((w,j)=>f(w)+'·'+pm(+f(M.V[j][0]))).join(' + ')+' = '+f(r0.o[0])}
function fullO(L){const p=R[L].p;return cols(D).map(cc=>'O'+L+'['+cc+'] = '+p.map((w,j)=>f(w)+'·'+pm(+f(M.V[j][cc]))).join(' + ')+' = '+f(R[L].o[cc])).join('<br>')+'<br><b>O'+L+' = '+vecs(R[L].o)+'</b>'}

const pickR=(t,k)=>R.slice(0,t).map(r0=>r0[k]);
function resid1(t,fn){const L=t-1,rr=R[L];
 return '<div class="rowflex">'+mtab('Output projection weight W_O [H, D] ('+D+'×'+D+')',WO,null,wt)+'</div>'+
 '<div class="rowflex">'+mtab('Layer input X [T, D] ('+TQ+'×'+D+')',X.slice(0,t),lab('X',t),fn)+op('+')+mtab('Projected attention output O·W_O [T, D] ('+TQ+'×'+D+')',pickR(t,'d'),null,fn)+op('=')+mtab('Hidden state after attention h [T, D] ('+TQ+'×'+D+')',pickR(t,'h'),lab('h',t),fn)+'</div>'+
 '<div class="note">(O'+L+'·W_O)[0] = '+rr.o.map((v,k)=>pm(+f(v))+'·'+pm(WO[k][0])).join(' + ')+' = '+f(rr.d[0])+'<br>h'+L+'[0] = X'+L+'[0] + (O'+L+'·W_O)[0] = '+pm(X[L][0])+' + '+pm(+f(rr.d[0]))+' = '+f(rr.h[0])+'</div>'}
function fullR1(L){const rr=R[L];return cols(D).map(cc=>'(O'+L+'·W_O)['+cc+'] = '+rr.o.map((v,k)=>pm(+f(v))+'·'+pm(WO[k][cc])).join(' + ')+' = '+f(rr.d[cc])).join('<br>')+'<br><br>'+
 cols(D).map(cc=>'h'+L+'['+cc+'] = '+pm(X[L][cc])+' + '+pm(+f(rr.d[cc]))+' = '+f(rr.h[cc])).join('<br>')+'<br><b>h'+L+' = '+vecs(rr.h)+'</b>'}

function mlp(t,fn){const L=t-1,rr=R[L];
 return '<div class="rowflex">'+mtab('Gate projection weight W_In1 [D, F] ('+D+'×'+DFF+')',WG,null,wt)+mtab('Up projection weight W_In2 [D, F] ('+D+'×'+DFF+')',WU,null,wt)+mtab('Down projection weight W_Out [F, D] ('+DFF+'×'+D+')',WD,null,wt)+'</div>'+
 '<div class="rowflex">'+mtab('Gate g = m·W_In1 [T, F] ('+TQ+'×'+DFF+')',pickR(t,'g'),lab('g',t),fn)+mtab('Up u = m·W_In2 [T, F] ('+TQ+'×'+DFF+')',pickR(t,'u'),lab('u',t),fn)+'</div>'+
 '<div class="rowflex">'+mtab('SiLU(g) [T, F] ('+TQ+'×'+DFF+')',pickR(t,'sg'),null,fn)+op('⊙ u =')+mtab('s = SiLU(g) ⊙ u [T, F] ('+TQ+'×'+DFF+')',pickR(t,'sw'),lab('s',t),fn)+'</div>'+
 '<div class="rowflex">'+mtab('MLP output y = s·W_Out [T, D] ('+TQ+'×'+D+')',pickR(t,'dn'),lab('y',t),fn)+'</div>'+
 '<div class="note">g'+L+'[0] = Σ_k m'+L+'[k]·W_In1[k][0] = '+rr.m.map((v,k)=>pm(+f(v))+'·'+pm(WG[k][0])).join(' + ')+' = '+f(rr.g[0])+
 '<br>u'+L+'[0] = Σ_k m'+L+'[k]·W_In2[k][0] = '+rr.m.map((v,k)=>pm(+f(v))+'·'+pm(WU[k][0])).join(' + ')+' = '+f(rr.u[0])+
 '<br>SiLU(g'+L+'[0]) = g / (1 + e^(−g)) = '+pm(+f(rr.g[0]))+' / (1 + e^('+fi(-rr.g[0])+')) = '+f(rr.sg[0])+
 '<br>s'+L+'[0] = SiLU(g'+L+'[0]) · u'+L+'[0] = '+pm(+f(rr.sg[0]))+' · '+pm(+f(rr.u[0]))+' = '+f(rr.sw[0])+
 '<br>y'+L+'[0] = Σ_k s'+L+'[k]·W_Out[k][0] = '+rr.sw.map((v,k)=>pm(+f(v))+'·'+pm(WD[k][0])).join(' + ')+' = '+f(rr.dn[0])+'</div>'}
function fullMLP(L){const rr=R[L];
 return cols(DFF).map(j=>'g'+L+'['+j+'] = '+rr.m.map((v,k)=>pm(+f(v))+'·'+pm(WG[k][j])).join(' + ')+' = '+f(rr.g[j])).join('<br>')+'<br><b>g'+L+' = '+vecs(rr.g)+'</b><br><br>'+
 cols(DFF).map(j=>'u'+L+'['+j+'] = '+rr.m.map((v,k)=>pm(+f(v))+'·'+pm(WU[k][j])).join(' + ')+' = '+f(rr.u[j])).join('<br>')+'<br><b>u'+L+' = '+vecs(rr.u)+'</b><br><br>'+
 cols(DFF).map(j=>'s'+L+'['+j+'] = SiLU('+f(rr.g[j])+') · '+pm(+f(rr.u[j]))+' = '+pm(+f(rr.sg[j]))+' · '+pm(+f(rr.u[j]))+' = '+f(rr.sw[j])).join('<br>')+'<br><b>s'+L+' = '+vecs(rr.sw)+'</b><br><br>'+
 cols(D).map(j=>'y'+L+'['+j+'] = '+rr.sw.map((v,k)=>pm(+f(v))+'·'+pm(WD[k][j])).join(' + ')+' = '+f(rr.dn[j])).join('<br>')+'<br><b>y'+L+' = '+vecs(rr.dn)+'</b>'}

function resid2(t,fn){const L=t-1,rr=R[L];
 return '<div class="rowflex">'+mtab('Hidden state after attention h [T, D] ('+TQ+'×'+D+')',pickR(t,'h'),lab('h',t),fn)+op('+')+mtab('MLP output y [T, D] ('+TQ+'×'+D+')',pickR(t,'dn'),lab('y',t),fn)+op('=')+mtab('Layer output X⁽²⁾ [T, D] ('+TQ+'×'+D+', input of layer 2)',pickR(t,'xn'),lab('X⁽²⁾',t),fn)+'</div>'+
 '<div class="note">X⁽²⁾'+L+'[0] = h'+L+'[0] + y'+L+'[0] = '+pm(+f(rr.h[0]))+' + '+pm(+f(rr.dn[0]))+' = '+f(rr.xn[0])+'</div>'}
function fullR2(L){const rr=R[L];return cols(D).map(j=>'X⁽²⁾'+L+'['+j+'] = '+pm(+f(rr.h[j]))+' + '+pm(+f(rr.dn[j]))+' = '+f(rr.xn[j])).join('<br>')+'<br><b>X⁽²⁾'+L+' = '+vecs(rr.xn)+'</b>'}

function lmhead(t){const L=t-1,rr=R[L],w=44;
 const cell=(txt,j,cls)=>'<div class="cell '+cls+'" style="width:'+w+'px'+(j===rr.arg?';font-weight:700;border-width:2px':'')+'">'+txt+'</div>';
 let g='<div class="col"><div class="ch">Logits and probabilities of token '+L+' ([1, V], 1×'+VOCAB+' each); the bold column is the greedy choice</div><div class="sg" style="grid-template-columns:76px repeat('+VOCAB+','+w+'px)"><div></div>';
 for(let j=0;j<VOCAB;j++)g+='<div class="ch" style="text-align:center;font-size:11px">id'+j+'</div>';
 g+='<div class="ch" style="font-size:11px">logits</div>'+rr.lg.map((v,j)=>cell(f(v),j,'new')).join('')+'<div class="ch" style="font-size:11px">probability</div>'+rr.pr.map((v,j)=>cell(f(v),j,'new')).join('')+'</div></div>';
 return '<div class="rowflex">'+mtab('Unembedding weight W_unembed [D, V] (language-model head, '+D+'×'+VOCAB+')',WL,null,wt)+'</div><div class="rowflex">'+g+'</div>'+
 '<div class="note">logits'+L+'[0] = Σ_k n'+L+'[k]·W_unembed[k][0] = '+rr.fn.map((v,k)=>pm(+f(v))+'·'+pm(WL[k][0])).join(' + ')+' = '+f(rr.lg[0])+
 '<br>probability'+L+'[j] = e^(logits'+L+'[j]) / Σ_i e^(logits'+L+'[i])'+
 '<br><b>Greedy choice: next token id = '+rr.arg+' (probability '+f(rr.pr[rr.arg])+')</b>'+
 (t<TMAX?'<br>The slider\'s next id is fixed at '+IDS[t]+', whatever this prediction is.':'')+'</div>'}
function fullLM(L){const rr=R[L],ex=rr.lg.map(v=>Math.exp(v)),z=ex.reduce((a,b)=>a+b,0);
 return cols(VOCAB).map(j=>'logits'+L+'['+j+'] = '+rr.fn.map((v,k)=>pm(+f(v))+'·'+pm(WL[k][j])).join(' + ')+' = '+f(rr.lg[j])).join('<br>')+
 '<br><br>Σ_i e^(logits'+L+'[i]) = '+ex.map(f).join(' + ')+' = '+f(z)+'<br>'+
 cols(VOCAB).map(j=>'probability'+L+'['+j+'] = e^('+f(rr.lg[j])+') / '+f(z)+' = '+f(ex[j])+' / '+f(z)+' = '+f(rr.pr[j])).join('<br>')+
 '<br><b>argmax = id '+rr.arg+'</b>'}
function flowSVG(t,mode){
 const kv=mode==='cache',pf=mode==='prefill';
 const BH=38,RH=48,L=t-1,rr=R[L],top=56,yb=top+L*RH+BH,HT=yb+80; // BH fits the stacked MathML fraction
 const oc=j=>pf||j===L?'d-amber':(kv?'d-teal':'d-coral'),src=j=>pf||j===L?'new':(kv?'cache':'again');
 const bx=(cls,x,y,w,h,txt)=>'<g class="dn '+cls+'"><rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="6"/><text x="'+(x+w/2)+'" y="'+(y+h/2)+'" style="font-size:13px">'+txt+'</text></g>';
 // nw: the new token's projections, drawn in the new-token colour
 const ar=(x1,y1,x2,y2,nw)=>'<line class="ln'+(nw?' nw':'')+'" x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" marker-end="url(#ah2'+(nw?'n':'')+')"/>';
 const pa=(d,nw)=>'<path class="ln'+(nw?' nw':'')+'" d="'+d+'" marker-end="url(#ah2'+(nw?'n':'')+')"/>';
 const mk=(id,c)=>'<marker id="'+id+'" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="var('+c+')"/></marker>';
 let g='<svg viewBox="0 0 940 '+HT+'" style="width:100%;max-width:940px;display:block;margin:10px 0" role="img"><title>How token '+L+' uses the keys and values</title>'+
 '<defs>'+mk('ah2','--text-muted')+mk('ah2n','--new-bd')+'</defs>';
 const lb=(x,y,s,a,nw)=>'<text class="lb" x="'+x+'" y="'+y+'" text-anchor="'+(a||'middle')+'" style="font-size:11px'+(nw?';fill:var(--new-bd)':'')+'">'+s+'</text>';
 // italic symbol + subscript, as in LaTeX; text after it goes in '<tspan dy="-3">' to undo the shift
 const sb=(b,s)=>'<tspan font-style="italic">'+b+'</tspan><tspan dy="3" style="font-size:75%'+(/[A-Z]/.test(s)?';font-style:italic':'')+'">'+s+'</tspan>';
 const mi=s=>'<mi>'+s+'</mi>',ms=(b,s)=>'<msub>'+mi(b)+'<mn>'+s+'</mn></msub>',br=s=>'<mo stretchy="false">'+s+'</mo>';
 // score formula as MathML, like attention.html: Z_L[j] = (Q_L·K_j)/√H = value; displaystyle keeps the fraction full size,
 // the sign sits inside <mn> so it is not spaced as a binary minus
 const zb=(y,j)=>'<g class="dn d-amber"><rect x="262" y="'+y+'" width="190" height="'+BH+'" rx="6"/><foreignObject x="262" y="'+y+'" width="190" height="'+BH+'"><div xmlns="http://www.w3.org/1999/xhtml" class="zf"><math displaystyle="true">'+
  ms('Z',L)+br('[')+'<mn>'+j+'</mn>'+br(']')+'<mo>=</mo><mfrac><mrow>'+ms('Q',L)+'<mo>·</mo>'+ms('K',j)+'</mrow><msqrt>'+mi('H')+'</msqrt></mfrac><mo>=</mo><mn>'+f(rr.s[j]).replace('-','−')+'</mn></math></div></foreignObject></g>';
 // gray group = one op over all rows; a single arrow into it = an input every row shares
 const grp=(x,w)=>'<g class="dn d-gray"><rect class="grp" x="'+x+'" y="'+(top-6)+'" width="'+w+'" height="'+(t*RH+2)+'" rx="8"/></g>';
 const hd=[[45,'Input <tspan font-style="italic">a</tspan>'],[160,'Keys'],[357,'3. Scores: row '+sb('Z',L)],[515,'3. Weights P'],[648,'4. Weight × value'],[842,'Output: row '+sb('O',L)+'<tspan dy="-3"> of </tspan><tspan font-style="italic">O</tspan>']];
 hd.forEach(([x,tx])=>g+='<text class="lb" x="'+x+'" y="22" text-anchor="middle" style="font-weight:500">'+tx+'</text>');
 g+='<text class="lb" x="357" y="40" text-anchor="middle" style="font-size:11.5px">all S = '+t+' computed this step (new '+sb('Q',L)+'<tspan dy="-3">)</tspan></text><text class="lb" x="648" y="40" text-anchor="middle" style="font-size:11.5px">V decides what</text>';
 g+=grp(256,202)+grp(470,90)+(kv?'':grp(12,66)+grp(644,82))+'<text class="lb" x="515" y="'+(yb+24)+'" text-anchor="middle" style="font-size:11.5px">softmax: sum = 1</text>';
 for(let j=0;j<t;j++){const y=top+j*RH,cy=y+BH/2,w=rr.p[j];
  if(!kv||j===L)g+=bx(oc(j),20,y,50,BH,sb('a',j))+ar(70,cy,128,cy,j===L)+lb(99,cy-5,'·'+sb('W','K'),0,j===L); // with a cache only the new row is projected
  g+=bx(oc(j),130,y,60,BH,sb('K',j))+lb(195,cy+4,src(j),'start')+
   ar(234,cy,260,cy)+zb(y,j)+ar(452,cy,470,cy)+
   '<rect x="480" y="'+(y+BH-10)+'" width="'+(70*w).toFixed(1)+'" height="5" rx="2" fill="#EF9F27"/>'+
   '<text x="515" y="'+(cy-2)+'" text-anchor="middle" dominant-baseline="central" style="font-size:13px;font-family:var(--font-mono);fill:var(--text-primary)">'+f(w)+'</text>'+
   ar(560,cy,576,cy)+'<text x="608" y="'+cy+'" text-anchor="middle" dominant-baseline="central" style="font-size:13px;font-family:var(--font-mono);fill:var(--text-primary)">'+f(w)+' ×</text>'+bx(oc(j),650,y,70,BH,sb('V',j))+
   '<path class="ln" d="M720 '+cy+'H732"/>'} // stub from V_j into the sum bracket
 // band under the rows: a (a_L with a cache) -> W_Q -> Q_L -> up into the scores group; a -> W_V -> up into V (V_L with a cache)
 const y1=yb+34,y2=yb+64,s0=kv?yb:yb+6; // Q box is a full-height box: y1 clears the groups, y2 runs under the Q box
 g+=pa('M55 '+s0+'V'+y1+'H124',1)+lb(90,y1-5,'·'+sb('W','Q'),0,1)+bx('d-amber',126,y1-BH/2,44,BH,sb('Q',L))+
  pa('M170 '+y1+'H357V'+(yb+8))+lb(349,y1-6,'same '+sb('Q',L)+'<tspan dy="-3"> for every row</tspan>','end')+
  pa('M35 '+s0+'V'+y2+'H685V'+(s0+2),1)+lb(240,y2-5,'·'+sb('W','V'),0,1); // new colour in both panels: it always yields V_L
 const sx=764,sy=top+L*RH/2+BH/2; // + sits on the middle of the V rows; the weights are already printed as "w ×"
 g+='<path class="ln" d="M732 '+(top+BH/2)+'V'+(yb-BH/2)+'"/>'+ar(732,sy,sx-15,sy)+
  '<g class="dn d-gray"><circle cx="'+sx+'" cy="'+sy+'" r="13"/><text x="'+sx+'" y="'+sy+'">+</text></g>'+ar(sx+13,sy,800,sy)+
  bx('d-purple',802,sy-BH/2,80,BH,sb('O',L))+'</svg>';
 const legend='<div class="legend" style="margin:0 0 4px"><span><span class="cell new"></span>computed this step</span>'+(pf?'':kv?'<span><span class="cell cache"></span>read from KV cache</span>':'<span><span class="cell redo"></span>recomputed (no cache)</span>')+'</div>';
 return '<div class="sub">K sets the weights, V supplies what is added; the numbers are the steps below</div>'+legend+g}
function cum(t,g){let s=0;for(let k=1;k<=t;k++)s+=g(k);return s}
// mode: prefill = whole prompt, first pass; redo = no cache, old rows recomputed; cache = new token only
function build(t,mode){
 const kv=mode==='cache',pf=mode==='prefill';
 TQ=kv?1:t;KV=kv;PF=pf;NT=t;
 const L=t-1,old=i=>pf||i===L?'new':'redo',only=i=>i===L?'new':'skip';
 const st=kv?only:old,kvc=kv?(i=>i===L?'new':'cache'):old;
 const Pfn=kv?((i,j)=>i!==L?'skip':j>i?'mask':'new'):((i,j)=>j>i?'mask':old(i));
 const rows=kv?'new token only (T = 1)':t===1?'1 row (T = S = 1)':'all '+t+' rows (T = S)';
 const n1=normBlock(t,st,X,A,G1,'X','a','γ₁','input_layernorm');
 const n2=normBlock(t,st,R.map(r0=>r0.h),R.map(r0=>r0.m),G2,'h','m','γ₂','post_attention_layernorm');
 // overview first: the whole attention path of the new token, before the step-by-step sections
 let h='<div class="sec" data-step="ov">'+head('ov','Attention overview','how token '+L+' uses the keys and values','steps 2 to 4'+(pf?', last row':''))+flowSVG(t,mode)+'</div>'+
 sec(0,'X = emb[ids]',kv?'only the new id '+IDS[L]:rows)+emb(t,st)+'</div>'+
 sec(1,'a = RMSNorm(X; γ₁)',rows)+n1.body+det('s1','Show all '+D+' columns of a'+L,n1.full)+'</div>'+
 sec(2,'Q = a·W_Q, K = a·W_K, V = a·W_V',rows)+(pf?status([['new','Computed in this pass:','all rows of Q, K and V ('+t+' each). K and V are kept in step 2b; Q is not needed after this pass.']]):kv?status([['new','Computed this step:','Q'+L+', K'+L+', V'+L+' (only the new token\'s row of each matrix: 3 vector-matrix products).'],['cache','Read from the KV cache:',L?'K0…K'+(L-1)+' and V0…V'+(L-1)+' (not recomputed).':'nothing yet (this is the first token).'],['skip','Not needed:',L?'Q0…Q'+(L-1)+' (old queries are never used again, so they are not cached).':'nothing.']]):status([['new','Computed for the new token:','Q'+L+', K'+L+', V'+L+'.'],['redo','Recomputed:',L?'Q0…Q'+(L-1)+', K0…K'+(L-1)+', V0…V'+(L-1)+' (identical to the previous step: '+(3*L)+' wasted vector-matrix products).':'nothing.']]))+qkv(t,st,kvc)+det('s2','Show all '+D+' columns of Q'+L+', K'+L+', V'+L,fullQKV(L))+'</div>';
 if(kv||pf)h+=sec('2b',pf?'cache = K, V':'append K'+L+' and V'+L,pf?'all '+t+(t===1?' row':' rows'):'row '+L)+cacheW(t)+'</div>';
 h+=sec(3,'Z = Q·Kᵀ/√H, P = softmax(Z + causal mask)',(kv||t===1?'1 query':t+' queries')+' × '+t+(t===1?' key':' keys'))+(pf?status([['new','Computed in this pass:',(t===1?'1 score that counts':(t*(t+1)/2)+' scores that count')+': row Zi compares Qi with K0…Ki, then softmax gives row Pi.'],['mask','Masked:',L?(t*L/2)+(t===2?' score':' scores')+' above the diagonal, where the key belongs to a later token.':'nothing (a single token has no later tokens).']]):kv?status([['new','Computed this step: row Z'+L,'= [Z'+L+'[0], …, Z'+L+'['+L+']] = [Q'+L+'·K0, …, Q'+L+'·K'+L+'] / √H → '+t+' new dot products, then softmax gives row P'+L+'. Every score in this row is new because Q'+L+' is new, even when the key comes from the cache.'],['cache','Read from the KV cache:',L?'K0…K'+(L-1)+' (used inside the new dot products).':'nothing yet.'],['skip','Not computed:',L?'rows Z0…Z'+(L-1)+' and P0…P'+(L-1)+'. Row Zi uses Qi, so it was computed when token i went through the model (in prefill, or in its own decode step) and is never needed again. Note that Z'+L+'[0] = Q'+L+'·K0/√H is not Z0[0] = Q0·K0/√H: same key, different query.':'nothing.']]):status([['new','Computed for the new token: row Z'+L,'('+t+' dot products), then row P'+L+'.'],['redo','Recomputed:',L?'rows Z0…Z'+(L-1)+' and P0…P'+(L-1)+' ('+(L*(L+1)/2)+' dot products, identical to earlier steps). The old tokens\' outputs of this layer are the inputs from which the next layer recomputes their K and V, so without a cache these rows are needed; with one layer, as here, nothing uses them.':'nothing.']]))+'<div class="rowflex">'+sgridS(t,Pfn)+op('softmax →')+pgrid(t,Pfn)+'</div>'+'<div class="note">'+sline(L)+'</div>'+det('s3','Show every dot product Q'+L+'·K_j in full',fullS(L))+'</div>'+
 sec(4,'O = P·V',rows)+(kv?status([['cache','Read from the KV cache:',L?'V0…V'+(L-1)+' (each multiplied by its weight in the new row P'+L+').':'nothing yet.']]):'')+'<div class="rowflex">'+mtab('Attention output O = P·V [T, H] ('+TQ+'×'+D+')',pickR(t,'o'),lab('O',t),st)+'</div><div class="note">'+oline(L)+'</div>'+det('s4','Show all '+D+' columns of O'+L,fullO(L))+'</div>'+
 sec(5,'h = X + O·W_O',rows)+resid1(t,st)+det('s5','Show all '+D+' columns of O'+L+'·W_O and h'+L,fullR1(L))+'</div>'+
 sec(6,'m = RMSNorm(h; γ₂)',rows)+n2.body+det('s6','Show all '+D+' columns of m'+L,n2.full)+'</div>'+
 sec(7,'y = (SiLU(m·W_In1) ⊙ (m·W_In2))·W_Out',rows)+mlp(t,st)+det('s7','Show all columns of g'+L+', u'+L+', s'+L+' and y'+L,fullMLP(L))+'</div>'+
 sec(8,'X⁽²⁾ = h + y (output of layer 1)',rows)+resid2(t,st)+det('s8','Show all '+D+' columns of X⁽²⁾'+L,fullR2(L))+
 (kv?'<div class="note" style="font-family:var(--font-sans)">✓ Every number of row '+L+' is identical to the no-cache version above</div>':'')+'</div>';
 TQ=1; // steps 9 and 10 use the last token only
 const n3=normBlock(t,only,R.map(r0=>r0.xn),R.map(r0=>r0.fn),G3,'X⁽²⁾','n','γ_f','model.norm','1');
 h+=sec(9,'n = RMSNorm(X⁽²⁾; γ_f)','last token only')+n3.body+det('s9','Show all '+D+' columns of n'+L,n3.full)+'</div>'+
 sec(10,'logits = n·W_unembed, probability = softmax(logits)','last token only')+lmhead(t)+det('s10','Show all '+VOCAB+' logits and probabilities of token '+L,fullLM(L))+'</div>';
 h+=pf?'<div class="stat">This pass: <b>'+(t*(t+1)/2)+'</b> unmasked dot '+(t===1?'product':'products')+', <b>'+t+'</b> '+(t===1?'row':'rows')+' through RMSNorm, Q/K/V projections and the MLP, <b>1</b> row through the LM head. The cache now holds <b>'+t+'</b> key/value '+(t===1?'pair':'pairs')+'.</div>'
      :kv?'<div class="stat">This step: <b>'+t+'</b> dot products, <b>1</b> row through RMSNorm, Q/K/V projections and the MLP. Cumulative dot products <b>'+cum(t,k=>k)+'</b> (from an empty cache, one token at a time). The cache holds <b>'+t+'</b> key/value pairs.</div>'
      :'<div class="stat">This step: <b>'+(t*(t+1)/2)+'</b> dot products, <b>'+t+'</b> rows through RMSNorm, Q/K/V projections and the MLP. Cumulative dot products <b>'+cum(t,k=>k*(k+1)/2)+'</b>, cumulative rows <b>'+cum(t,k=>k)+'</b> (one token at a time from S = 1).</div>';
 return h}
// Words are illustrative only: the panels use random weights, so their token ids and greedy choices do not spell this sentence.
const WORDS=['Never','Gonna','give','you','up','never','gonna','let','you','down'];
const dq=s=>'"'+s+'"',nextW=t=>t<WORDS.length?dq(WORDS[t]):'the next token';
// strip shown on both pages: a prompt of n tokens, what prefill hands over, and the first decode step (S = n+1); n = 1..9
const handoffHTML=n=>{const old=n===1?'row 0':'rows 0 to '+(n-1);return '<div class="ho"><a href="prefill.html?s='+n+'#diagram"><b>Prefill</b>'+dq(WORDS.slice(0,n).join(' '))+'<br>S = '+n+', T = '+n+'; writes K, V '+old+'</a>'+
 '<span class="hoa">→</span><div><b>Handed over</b>token '+n+' (counting from 0): '+nextW(n)+'<br>KV cache: '+old+'</div><span class="hoa">→</span>'+
 '<a href="decode.html?s='+(n+1)+'#diagram"><b>First decode step</b>input '+nextW(n)+'<br>S = '+(n+1)+', T = 1; appends row '+n+', then attention reads rows 0 to '+n+'</a></div>'};
// panels = [[element id, build mode], ...]; section ids become <element id>-s<step>
function showPanels(t,panels){
 panels.forEach(([id,mode])=>{const el=document.getElementById(id);el.innerHTML=build(t,mode);
  el.querySelectorAll('.sec[data-step]').forEach(e=>e.id=id+'-s'+e.dataset.step)});
 document.querySelectorAll('details').forEach(d=>d.addEventListener('toggle',()=>{const k=d.dataset.k;if(d.open)OPEN.add(k);else OPEN.delete(k);
  document.querySelectorAll('details[data-k="'+k+'"]').forEach(o=>{if(o!==d&&o.open!==d.open)o.open=d.open})}))}
// re-render without moving the section being read; the page defines render(t)
function keepView(t){
 const barH=document.getElementById('controls').getBoundingClientRect().bottom;
 let key=null,off=0;
 outer:for(const sc of document.querySelectorAll('.sec[id]')){if(sc.getBoundingClientRect().bottom<=barH)continue;
  const ch=sc.children;for(let k=0;k<ch.length;k++){const r=ch[k].getBoundingClientRect();if(r.bottom>barH){key=[sc.id,k];off=r.top;break outer}}}
 render(t);
 if(key){const sc=document.getElementById(key[0]),el=sc&&(sc.children[key[1]]||sc);
  if(el){const d=el.getBoundingClientRect().top-off;if(Math.abs(d)>1)window.scrollBy({top:d,behavior:'instant'})}}}
