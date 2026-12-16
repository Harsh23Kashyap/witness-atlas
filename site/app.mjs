const names = {
  original: 'Full input', final_frozen: 'Final · frozen transforms', final: 'Final witnesses',
  cascade: 'All-pool union', uniform_final: 'Random · final size', uniform_cascade: 'Random · union size',
  fps_final: 'Farthest · final size', fps_cascade: 'Farthest · union size'
};
const descriptions = {
  original: 'All 1,024 input points. Reference prediction, including any error.',
  final_frozen: 'Final witnesses evaluated using the original full-input transforms. A mechanism check, not an independent compressed inference.',
  final: 'Final-pool witnesses only. Both learned transforms are recomputed from the retained points.',
  cascade: 'Union of witnesses at the input alignment, feature alignment and final pools. Both transforms are recomputed.',
  uniform_final: 'Deterministic uniform sample matched to this shape’s final-witness count.',
  uniform_cascade: 'Deterministic uniform sample matched to this shape’s all-pool union count.',
  fps_final: 'Farthest-point sample matched to the final-witness count, starting at point zero.',
  fps_cascade: 'Farthest-point sample matched to the union count, starting at point zero.'
};
const $ = id => document.getElementById(id);
let data, evidenceHash, selected = 0, method = 'cascade', matches = [], timer, phase = -1;
let draft = '', saved = '', undo = '', observer;
const storageKey = 'witness-atlas-review-v1';
const esc = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function softmax(logits) {
  const max = Math.max(...logits), exp = logits.map(v => Math.exp(v-max)), total = exp.reduce((a,b)=>a+b,0);
  return exp.map(v => v/total);
}
function stop() { clearInterval(timer); timer = undefined; if ($('play')) $('play').textContent = 'Play explanation'; }
function stage(next) {
  phase = next;
  document.querySelectorAll('.stage').forEach((e,i)=>e.classList.toggle('active', i===phase));
  $('stage-label').textContent = phase < 0 ? 'All three stages shown.' : `Stage ${phase+1} of 3: ${['input alignment','feature alignment','final descriptor'][phase]}.`;
}
function saveState() {
  try { localStorage.setItem(storageKey, JSON.stringify({selected,method,note:saved})); return true; }
  catch { $('note-status').textContent = 'Browser storage unavailable. Export your note to keep it.'; return false; }
}
function renderOptions() {
  const query = $('search').value.trim().toLowerCase();
  matches = data.records.map((r,i)=>({r,i})).filter(({r})=>`${r.id} ${data.classes[r.label]}`.toLowerCase().includes(query)).map(x=>x.i);
  $('case').innerHTML = matches.map(i=>`<option value="${i}">${esc(data.classes[data.records[i].label])} · ${esc(data.records[i].id.split('/').pop())}</option>`).join('');
  $('case').value = String(selected);
  $('case-count').textContent = `${matches.length} of ${data.records.length} shapes match.`;
  $('case').disabled = matches.length===0;
  $('previous').disabled = matches.length===0 || matches.indexOf(selected)<=0;
  $('next').disabled = matches.length===0 || matches.indexOf(selected)===matches.length-1;
}
function renderCase() {
  const r = data.records[selected], a = r.arms[method], original = r.arms.original;
  $('case-heading').textContent = r.id;
  $('truth').textContent = `Label: ${data.classes[r.label]} · original prediction: ${data.classes[original.prediction]}${original.prediction===r.label ? ' (correct)' : ' (incorrect)'}`;
  $('method-note').textContent = descriptions[method];
  $('methods').innerHTML = Object.entries(names).map(([key,label])=>`<button type="button" data-method="${key}" aria-pressed="${method===key}">${label}</button>`).join('');
  $('metrics').innerHTML = `<div><strong>${a.indices.length}<small> / 1,024</small></strong>points retained</div><div class="${a.preserved?'good':'drift'}"><strong>${a.preserved?'Preserved':'Changed'}</strong>original logits</div><div><strong>${a.max_abs_error.toExponential(2)}</strong>largest absolute drift</div>`;
  const kept = new Set(a.indices);
  $('index-map').innerHTML = Array.from({length:1024},(_,i)=>`<span class="${kept.has(i)?'kept':''}" aria-hidden="true"></span>`).join('');
  $('index-map').setAttribute('aria-label',`${a.indices.length} of 1024 point indices retained by ${names[method]}.`);
  const ref = softmax(original.logits), actual = softmax(a.logits);
  const top = ref.map((v,i)=>({v,i})).sort((a,b)=>b.v-a.v).slice(0,5);
  $('scores').innerHTML = top.map(({v,i})=>`<div class="score">${esc(data.classes[i])}: ${(100*actual[i]).toFixed(2)}% <span class="muted">(original ${(100*v).toFixed(2)}%)</span><div class="track" aria-hidden="true"><div class="bar" style="width:${100*actual[i]}%"></div><div class="ref" style="width:${100*v}%"></div></div></div>`).join('');
  renderOptions();
}
function choose(i) { selected = i; renderCase(); }
function bind() {
  $('theme').onclick = () => { document.body.classList.toggle('dark'); $('theme').textContent = document.body.classList.contains('dark') ? 'Light appearance' : 'Dark appearance'; };
  $('search').oninput = renderOptions;
  $('case').onchange = e => choose(Number(e.target.value));
  $('previous').onclick = () => { const i = matches.indexOf(selected); if (i>0) choose(matches[i-1]); };
  $('next').onclick = () => { const i = matches.indexOf(selected); if (i>=0 && i<matches.length-1) choose(matches[i+1]); };
  $('methods').onclick = e => { const b = e.target.closest('[data-method]'); if (b) { method = b.dataset.method; renderCase(); } };
  $('note').value = draft;
  $('note').oninput = e => { draft = e.target.value; };
  $('save-note').onclick = () => { undo = saved; saved = draft; if (saveState()) $('note-status').textContent = 'Review note saved in this browser.'; };
  $('undo-note').onclick = () => { const previous = saved; saved = undo; undo = previous; draft = saved; $('note').value = draft; if (saveState()) $('note-status').textContent = 'Previous saved note restored.'; };
  $('clear-note').onclick = () => { undo = saved; draft = saved = ''; $('note').value = ''; if (saveState()) $('note-status').textContent = 'Note cleared. Undo can restore it.'; };
  $('export').onclick = () => {
    const r = data.records[selected];
    const memo = {study:'Witness Atlas',scope:data.scope,evidence_sha256:evidenceHash,raw_sha256:data.raw_sha256,checkpoint_sha256:data.checkpoint_sha256,
      shape:r.id,truth:data.classes[r.label],method,original:r.arms.original,selected:r.arms[method],review_note:draft,
      limitations:['Saved replay, not live inference','One checkpoint and 120 stratified shapes','Preservation does not improve correctness','Full input needed to find witnesses','First-run recomputed transforms not saved per arm']};
    const url = URL.createObjectURL(new Blob([JSON.stringify(memo,null,2)+'\n'],{type:'application/json'}));
    const a = document.createElement('a'); a.href = url; a.download = `witness-atlas-${selected+1}-${method}.json`; a.click();
    setTimeout(()=>URL.revokeObjectURL(url),1000); $('note-status').textContent = 'Comparison JSON prepared for download.';
  };
  $('play').onclick = () => {
    if (timer) { stop(); return; }
    if (matchMedia('(prefers-reduced-motion: reduce)').matches) { stage((phase+1)%3); $('stage-label').textContent += ' Reduced motion: advance manually.'; return; }
    stage(0); $('play').textContent = 'Pause explanation';
    timer = setInterval(()=> { if (phase>=2) { stop(); return; } stage(phase+1); },1000);
  };
  $('step').onclick = () => { stop(); stage((phase+1)%3); };
  $('reset').onclick = () => { stop(); stage(-1); };
  observer?.disconnect(); observer = new IntersectionObserver(entries=>{ if (!entries[0].isIntersecting) stop(); }); observer.observe($('explanation'));
}
async function load() {
  $('retry').disabled = true; $('load-error').hidden = true; $('load-status').textContent = 'Checking saved evidence…';
  try {
    const [response, checksum] = await Promise.all([fetch('data.json',{cache:'no-store'}),fetch('data.sha256',{cache:'no-store'})]);
    if (!response.ok || !checksum.ok) throw Error('Saved evidence could not be loaded.');
    const bytes = await response.arrayBuffer();
    evidenceHash = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))).map(x=>x.toString(16).padStart(2,'0')).join('');
    if (evidenceHash !== (await checksum.text()).trim()) throw Error('Evidence checksum differs. Controls stay unavailable.');
    data = JSON.parse(new TextDecoder().decode(bytes));
    if (data.records.length!==120 || data.classes.length!==40) throw Error('Evidence structure is incomplete.');
    try { const s = JSON.parse(localStorage.getItem(storageKey)||'null'); if (s) { selected = Number.isInteger(s.selected)&&s.selected>=0&&s.selected<120?s.selected:0; method = s.method in names?s.method:'cascade'; saved = typeof s.note==='string'?s.note:''; draft = saved; } } catch {}
    $('computed').hidden = false;
    document.querySelector('.mosaic').innerHTML = '<span aria-hidden="true"></span>'.repeat(120);
    $('summary').innerHTML = Object.entries(names).map(([key,label])=>{const s=data.summary[key];return `<tr><th scope="row">${label}</th><td>${s.preserved}/120</td><td>${s.top1_matches}/120</td><td>${s.correct}/120</td><td>${s.mean_points.toFixed(1)}</td></tr>`;}).join('');
    bind(); renderCase(); $('load-status').textContent = 'Saved evidence checksum verified. 120 shapes available.';
  } catch (error) { $('computed').hidden = true; $('load-error').hidden = false; $('error-text').textContent = error.message; $('load-status').textContent = 'Evidence unavailable.'; }
  finally { $('retry').disabled = false; }
}
$('retry').onclick = load;
$('theme').onclick = () => { document.body.classList.toggle('dark'); $('theme').textContent = document.body.classList.contains('dark') ? 'Light appearance' : 'Dark appearance'; };
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
matchMedia('(prefers-reduced-motion: reduce)').addEventListener('change',stop);
document.addEventListener('study:restore',()=>{stop();if(data){bind();renderCase();}});
load();
