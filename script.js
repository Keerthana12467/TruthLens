
const pages={home:['Overview','home'],analyze:['Analyze audio','analyzePage'],history:['Analysis history','historyPage'],guide:['Safety guide','guidePage']};

const navs=[...document.querySelectorAll('.nav')],sections=[...document.querySelectorAll('.page')],sidebar=document.getElementById('sidebar'),toast=document.getElementById('toast');

let selectedFile=null,toastTimer;

function notify(t){
  toast.textContent=t;
  toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer=setTimeout(()=>toast.classList.remove('show'),3500);
}

function go(name){
  if(!pages[name])return;
  sections.forEach(s=>s.classList.toggle('active',s.id===pages[name][1]));
  navs.forEach(n=>n.classList.toggle('active',n.dataset.page===name));
  document.getElementById('crumb').textContent=pages[name][0];
  sidebar.classList.remove('open');
  window.scrollTo({top:0,behavior:'smooth'});
}

document.querySelectorAll('[data-page]').forEach(x=>x.addEventListener('click',e=>{
  e.preventDefault();
  go(x.dataset.page);
}));

document.querySelectorAll('[data-goto]').forEach(x=>x.addEventListener('click',()=>go(x.dataset.goto)));

document.getElementById('menu').addEventListener('click',()=>sidebar.classList.toggle('open'));

const input=document.getElementById('audio'),
drop=document.getElementById('drop'),
filebox=document.getElementById('filebox'),
player=document.getElementById('player'),
analyze=document.getElementById('analyze');

function formatBytes(n){
  return n<1048576
    ?Math.max(1,Math.round(n/1024))+' KB'
    :(n/1048576).toFixed(2)+' MB';
}

function choose(f){
  if(!f)return;

  selectedFile=f;
  document.getElementById('filename').textContent=f.name;
  document.getElementById('filesize').textContent=formatBytes(f.size);
  filebox.classList.remove('hide');
  analyze.disabled=false;

  // Browser playback depends on codec; backend conversion still may work if preview fails.
  try{
    if(player.src)URL.revokeObjectURL(player.src);
    player.src=URL.createObjectURL(f);
    player.classList.remove('hide');
    player.onerror=()=>notify('Browser preview is unavailable for this codec; try Analyze recording anyway.');
  }catch(e){
    player.classList.add('hide');
  }

  document.getElementById('results').classList.add('hide');
  notify('File selected. The backend will attempt automatic conversion.');
}

input.addEventListener('change',e=>choose(e.target.files[0]));

['dragenter','dragover'].forEach(n=>drop.addEventListener(n,e=>{
  e.preventDefault();
  drop.classList.add('dragover');
}));

['dragleave','drop'].forEach(n=>drop.addEventListener(n,e=>{
  e.preventDefault();
  drop.classList.remove('dragover');
}));

drop.addEventListener('drop',e=>choose(e.dataTransfer.files[0]));

document.getElementById('remove').addEventListener('click',()=>{
  selectedFile=null;
  input.value='';
  player.pause();
  if(player.src)URL.revokeObjectURL(player.src);
  player.removeAttribute('src');
  player.load();
  player.classList.add('hide');
  filebox.classList.add('hide');
  analyze.disabled=true;
  document.getElementById('results').classList.add('hide');
  notify('Audio removed.');
});

function setBusy(b){
  analyze.disabled=b||!selectedFile;
  document.getElementById('progress').classList.toggle('hide',!b);
  document.getElementById('progressText').textContent='Converting, transcribing and analyzing…';
}

function showResults(data){
  document.getElementById('results').classList.remove('hide');
  document.getElementById('score').textContent=String(data.risk_score??0);
  document.getElementById('riskBadge').textContent=data.risk_level||'REVIEW';
  document.getElementById('riskTitle').textContent=(data.risk_level||'Review')+' risk assessment';
  document.getElementById('riskSummary').textContent=data.summary||'Review the transcript and flags carefully.';
  document.getElementById('transcript').textContent=data.transcript||'(No transcript returned.)';

  const flags=document.getElementById('flags');
  flags.replaceChildren();

  (data.flags||[]).forEach(t=>{
    const el=document.createElement('span');
    el.className='flag';
    el.textContent=t;
    flags.appendChild(el);
  });

  if(!(data.flags||[]).length){
    const el=document.createElement('span');
    el.className='flag safe';
    el.textContent='No configured warning phrases detected';
    flags.appendChild(el);
  }

  document.getElementById('advice').textContent=data.advice||'Verify the caller through an independent trusted channel. A score is not proof of fraud.';
  document.getElementById('results').scrollIntoView({behavior:'smooth',block:'start'});
}

analyze.addEventListener('click',async()=>{
  if(!selectedFile)return;

  setBusy(true);

  document.getElementById('note').textContent='Your file is being sent to the deployed TruthLens backend. Large files may take a while.';

  try{
    const form=new FormData();
    form.append('file',selectedFile);

    const response=await fetch('https://truthlens-production-29b3d5b0.up.railway.app/analyze',{
      method:'POST',
      body:form
    });

    let data;

    try{
      data=await response.json();
    }catch{
      throw new Error('Backend returned an unreadable response. Check the Railway deployment logs.');
    }

    if(!response.ok){
      throw new Error(data.detail||'Analysis failed. Check the Railway backend logs.');
    }

    showResults(data);
    notify('Analysis completed. Review the transcript and warning signals.');

  }catch(err){
    notify('Could not analyze: '+err.message);
    document.getElementById('note').textContent='Make sure the Railway backend is online and configured correctly. Check the Railway deployment logs.';
  }finally{
    setBusy(false);
  }
});

const modal=document.getElementById('modal');

document.getElementById('help').addEventListener('click',()=>modal.classList.remove('hide'));

function closeModal(){
  modal.classList.add('hide');
}

document.getElementById('close').addEventListener('click',closeModal);
document.getElementById('okay').addEventListener('click',closeModal);

modal.addEventListener('click',e=>{
  if(e.target===modal)closeModal();
});
