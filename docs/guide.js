'use strict';
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const icon = name => '<svg class="icon" aria-hidden="true"><use href="#'+name+'"/></svg>';
const topics = [
  ['Basics','PCOS basics','<g fill="#db5f40">'+Array.from({length:8},(_,i)=>'<ellipse cx="40" cy="21" rx="10" ry="19" transform="rotate('+i*45+' 40 40)"/>').join('')+'</g><circle cx="40" cy="40" r="13" fill="#ffda71"/><circle cx="40" cy="40" r="6" fill="#8f431f"/>'],
  ['Symptoms','Symptoms','<path d="M35 73C10 51 39 29 60 9" fill="none" stroke="#205c4d" stroke-width="3"/><path fill="#387759" d="M28 56Q-1 51 10 17Q34 24 28 56M27 57Q56 29 76 41Q57 73 27 57"/><path fill="#83ac62" d="M36 36Q31 3 70 4Q63 31 36 36"/><path d="M29 55 14 28m16 28 31-10M35 36l26-25" stroke="#27503a" fill="none" stroke-width="1.5"/>'],
  ['Care','Diagnosis & care','<path fill="#9872b0" d="M40 71C8 51 1 36 6 21Q17-1 40 19Q61-2 74 21C81 38 63 56 40 71Z"/><path d="M40 24v27M26.5 37.5h27" stroke="#fff4d7" stroke-width="9" stroke-linecap="round"/>'],
  ['Fertility','Fertility','<path d="M40 72V31" stroke="#3b7051" stroke-width="4"/><path fill="#477754" d="M40 72Q15 72 7 44Q32 41 40 72M40 72Q45 40 74 42Q68 65 40 72"/><path d="M40 44Q10 45 17 9L31 18 40 1 50 18 65 8Q70 41 40 44" fill="#ec8634"/><path d="M40 44Q19 35 17 9Q45 24 40 44" fill="#cf562f"/>'],
  ['Daily life','Daily life','<circle cx="40" cy="40" r="21" fill="#efa336"/><g stroke="#cc662e" stroke-width="4" stroke-linecap="round">'+Array.from({length:12},(_,i)=>'<path d="M40 4v7" transform="rotate('+i*30+' 40 40)"/>').join('')+'</g><path d="M27 39q5 5 10 0m6 0q5 5 10 0M36 48q4 4 8 0" stroke="#7a411f" stroke-width="2" fill="none"/>']
];
const external = ({url,label}) => {
  const a = document.createElement('a');
  a.href=url; a.target='_blank'; a.rel='noreferrer noopener'; a.textContent=label+' ↗';
  return a;
};
const sources = new Map(library.flatMap(q=>q.sources).map(s=>[s.url,s]));
$('#references').append(...[...sources.values()].map(external));

function entry(item, open=false) {
  const detail=document.createElement('details');
  const title=document.createElement('summary');
  title.textContent=item.question;
  title.insertAdjacentHTML('beforeend',icon('plus'));
  const body=document.createElement('p');
  body.textContent=item.answer;
  const links=document.createElement('div');
  links.className='refs';
  links.append(...item.sources.map(external));
  detail.append(title,body,links);
  detail.open=open;
  return detail;
}
function browse(category='',expanded=true,focus=true) {
  const hits=library.filter(q=>!category || q.category===category);
  const heading=$('#filter');
  heading.textContent=category ? topics.find(t=>t[0]===category)[1] : expanded ? 'All questions' : 'Common questions';
  $('#list').replaceChildren(...hits.slice(0,expanded?hits.length:5).map(item=>entry(item)));
  $('#more').hidden=expanded;
  $('#reset').hidden=!category;
  all('.topic').forEach(btn=>btn.setAttribute('aria-pressed',String(btn.dataset.topic===category)));
  if(focus){heading.focus({preventScroll:true});$('#questions').scrollIntoView()}
}
topics.forEach(([id,name,svg])=>{
  const button=document.createElement('button');
  button.dataset.topic=id; button.className='topic';
  button.innerHTML='<svg class="stamp" aria-hidden="true" viewBox="0 0 80 80">'+svg+'</svg>'+icon('arrow')+'<b>'+name+'</b>';
  button.addEventListener('click',()=>browse(id));
  $('#cards').append(button);
});
browse('',false,false);
$('#browse').onclick=$('#reset').onclick=()=>browse();
$('#more').onclick=()=>{
  const first=entry(library[5]);
  $('#list').append(first,...library.slice(6).map(item=>entry(item)));
  $('#more').hidden=true; $('#filter').textContent='All questions';
  first.querySelector('summary').focus();
};
const normalize=text=>text.toLowerCase().replace(/[^a-z0-9]+/g,' ').trim();
function match(text) {
  const normalized=normalize(text);
  const hay=' '+normalized+' ';
  const generic=new Set(['pcos','pcod','pmos','what is pcos','polycystic','ovarian syndrome']);
  const justBasics=/^(what (is|s) )?(pcos|pcod|pmos|polycystic ovar(y|ian) syndrome)$/.test(normalized);
  return library.map(item=>{
    const scores=item.keywords.filter(k=>!generic.has(k)||justBasics)
      .filter(k=>hay.includes(' '+k+' ')).map(k=>k.split(' ').length**2);
    let score=scores.reduce((a,b)=>a+b,0);
    if(normalized===normalize(item.question))score+=100;
    if(item.id==='diagnosis' && /\b(have i got|am i suffering|is it|do i have|have i|might i have) (pcos|pcod|pmos)\b/.test(normalized))score+=20;
    return {item,score};
  }).filter(x=>x.score).sort((a,b)=>b.score-a.score).map(x=>x.item);
}
const results=$('#results'), refine=$('#refine'), hits=$('#hits');
function note(text){
  const p=document.createElement('p');p.textContent=text;hits.append(p);return p;
}
let request=null;
let retryAt=0, ticking;
function refreshLimit(){
  clearTimeout(ticking);
  const seconds=Math.ceil((retryAt-Date.now())/1000);
  const btn=$('#runAI');
  btn.disabled=!!request||seconds>0;
  btn.textContent=seconds>0?'Try again in '+seconds+'s':'Send to Mistral';
  if(seconds>0)ticking=setTimeout(refreshLimit,500);
}

function cancelAI(){
  if(request)request.abort();
  request=null;
  $('#ai').hidden=true;
  refreshLimit();
  $('#aiStatus').textContent='';
}
refine.addEventListener('input',()=>search(refine.value.trim()));
results.addEventListener('close',()=>{if(!results.open)cancelAI()});
function search(text) {
  cancelAI();
  hits.replaceChildren();
  const query=normalize(text);
  $('#clear').hidden=!text;
  if(/\b(emergency|urgent|unbearable|severe pain|severe pelvic pain|bleeding heavily|heavy bleeding|fainting|fainted|passing out|can t breathe|chest pain|kill myself|suicidal|overdose|self harm)\b/.test(query)){
    note('This library can’t assess urgent symptoms. If you may be in danger, contact local emergency services or go to the nearest emergency department now. For other urgent concerns, seek prompt medical care.');
    return;
  }
  if(/\b(dose|dosage|mg|prescribe|how much medication)\b/.test(query)){
    note('This guide cannot recommend a dose. Ask your prescriber or pharmacist about your medication.');return;
  }
  if(/\b(pain|bleeding|cramps|cramping)\b/.test(query)){
    const p=note('Severe or worsening pelvic pain, or pelvic pain with faintness or heavy bleeding, needs emergency care. Seek urgent medical advice for pelvic pain if you could be pregnant. ');
    p.append(external({label:'NHS guidance',url:'https://www.nhs.uk/conditions/pelvic-pain/'}));
  }
  $('#ai').hidden=query.length<2 || /@|(?:\d[ .+-]?){7}/.test(text) || /\b(pain|bleeding|cramps|cramping)\b/.test(query);
  const matches=query?match(query):[];
  if(text && !query){note('Please try a question in English, or browse the topics on the home page.');return;}
  if(!matches.length){
    note(query?'No close match in this library. Try a topic like “periods”, “diet” or “fertility”. For a personal concern, ask a healthcare professional.':'Popular questions');
    if(query)return;
  } else note('Closest questions in the guide');
  const items=matches.length?matches.slice(0,4):library.slice(0,5);
  hits.append(...items.map((item,i)=>entry(item,i===0&&!!matches.length)));
}
$('#ask').onsubmit=e=>{
  e.preventDefault();refine.value=$('#query').value.trim();$('#query').value='';
  search(refine.value);results.showModal();refine.focus({preventScroll:true});results.scrollTop=0;
};
$('#again').onsubmit=e=>{e.preventDefault();search(refine.value);results.scrollTop=0};
$('#clear').onclick=()=>{refine.value='';search('');refine.focus()};
results.addEventListener('close',()=>{if(results.open)return;refine.value='';hits.replaceChildren()});
const plan=$('#plan');
const print=$('#print');
function count(){
  const n=all('.choices input:checked').length;
  print.disabled=!n;print.textContent=n?'Print selected ('+n+')':'Print selected';
}
for(const q of ['Could another condition explain my symptoms?','Which tests would help, and what would the results mean?','What changes in my periods should I watch for?','Which care options fit my goals, and what side effects should I know about?','Should I have my blood pressure or blood sugar checked?','How could PCOS affect my plans for pregnancy?','What support is available for my mood or mental health?','When should we follow up?']){
  const label=document.createElement('label');
  const box=document.createElement('input');box.type='checkbox';box.autocomplete='off';box.onchange=count;
  label.append(box,document.createTextNode(q));$('.choices').append(label);
}
$('#uncheck').onclick=()=>{all('.choices input').forEach(i=>i.checked=false);count()};
print.onclick=()=>window.print();
all('[data-open]').forEach(btn=>btn.onclick=()=>$('#'+btn.dataset.open).showModal());
all('dialog').forEach(dialog=>{
  dialog.querySelectorAll('.x,.done').forEach(btn=>btn.onclick=()=>dialog.close());
  dialog.onclick=e=>{if(e.target===dialog)dialog.close()};
});
function menu(open){
  $('#nav').classList.toggle('open',open);$('#hamburger').setAttribute('aria-expanded',String(open));
  $('#hamburger').innerHTML=icon(open?'close':'menu');
}
$('#hamburger').onclick=()=>menu(!$('#nav').classList.contains('open'));
document.addEventListener('click',e=>{if(!e.composedPath().includes($('#hamburger')) && $('#nav').classList.contains('open'))menu(false)});
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&$('#nav').classList.contains('open')){menu(false);$('#hamburger').focus()}});
window.addEventListener('pagehide',()=>{
  $('#query').value='';refine.value='';hits.replaceChildren();
  all('dialog[open]').forEach(d=>d.close());$('#uncheck').click();
});
if(location.hash==='#questions')browse();
$('#runAI').onclick=async()=>{
  const question=refine.value.trim();
  if(request || $('#ai').hidden || !question)return;
  const current=new AbortController();
  request=current;
  const status=$('#aiStatus');
  $('#runAI').disabled=true;
  status.textContent='Writing a reply… The first request may take a minute.';
  const timer=setTimeout(()=>current.abort(),90000);
  try{
    const response=await fetch('https://ovaguide-meetskull001.onrender.com/query',{
      method:'POST',headers:{'Content-Type':'application/json'},credentials:'omit',
      redirect:'error',referrerPolicy:'no-referrer',body:JSON.stringify({question}),signal:current.signal
    });
    if(response.status===429){
      const limit=await response.json();
      retryAt=Date.now()+1000*(limit.retry||61);
      if(current===request)status.textContent='AI is at capacity. Private results are still available.';
      return;
    }
    if(!response.ok)throw Error();
    const data=await response.json();
    if(current!==request)return;
    const items=data.ids.map(id=>library.find(q=>q.id===id)).filter(Boolean);
    if(!items.length){status.textContent='The guide can’t answer this reliably. Try another PCOS question.';return;}
    if(data.mode==='generated' && typeof data.answer==='string' && data.answer.trim()){
      const box=document.createElement('article');
      box.className='reply';
      const title=document.createElement('strong');
      title.textContent='Mistral AI';
      const reply=document.createElement('p');
      reply.textContent=data.answer;
      const references=document.createElement('div');
      references.className='refs';
      references.append(...Array.from(new Map(items.flatMap(item=>item.sources).map(s=>[s.url,s])).values()).map(external));
      box.append(title,reply,references);
      hits.replaceChildren(box,...items.map(item=>entry(item)));
      status.textContent='AI-generated information. Check the linked sources.';
      return;
    }
    if(data.retry)retryAt=Date.now()+1000*data.retry;
    hits.replaceChildren(...items.map((q,i)=>entry(q,i===0)));
    status.textContent=data.retry?'AI reply limit reached. Here’s the closest guide answer.':'Showing a guide answer instead of an AI reply.';
  }catch{
    if(current===request)status.textContent='AI search is unavailable. Your private results are below.';
  }finally{
    clearTimeout(timer);
    if(current===request){request=null;$('#runAI').disabled=false}
  }
};
