<!doctype html>
<html lang="ru"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Арифметика внутри трансформера · НПК</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f4f1;color:#192720;font:16px/1.53 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif}
main{width:min(1090px,93%);margin:0 auto 50px}
header,.flex,.bar,nav,form,.samples{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header,.bar{justify-content:space-between}
header{margin-top:24px;padding-bottom:15px;border-bottom:1px solid #c8d0c8}
.label,.eyebrow{font-size:11px;letter-spacing:1.55px;font-weight:700;text-transform:uppercase}
.eyebrow{color:#366856}
.pill{display:inline-flex;align-items:center;gap:8px;font-size:13px;font-weight:550;color:#355448}
.pill:before{content:"";width:8px;height:8px;background:#1f9f70;border-radius:20px;box-shadow:0 0 0 4px #d5e9dd}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(35px,5vw,62px);line-height:1.04;letter-spacing:-.043em;font-weight:650;margin:32px 0 12px}
h2{font-size:clamp(22px,3vw,29px);letter-spacing:-.023em;line-height:1.14}
h3{font-size:17px}
.lead{font-size:clamp(16px,1.9vw,19px);color:#425449;max-width:820px;margin-bottom:25px}
.card{background:#fff;border-radius:21px;padding:clamp(16px,3vw,30px);margin-top:14px;border:1px solid #dfe4dc}
.calc{background:#102e27;color:#fff;border:none}
.calc .eyebrow{color:#b4d7c6}
nav{gap:4px;padding:4px;background:#214239;border-radius:13px}
button,input{font:inherit;color:inherit}
button{border:none;cursor:pointer;font-weight:600;background:none;transition:background .12s}
button:focus-visible,input:focus-visible{outline:3px solid #fc9b48;outline-offset:3px}
nav button{padding:8px 13px;border-radius:10px;font-size:14px}
nav button[aria-pressed=true]{background:#caf7ac;color:#172e20}
nav button:not([aria-pressed=true]):hover,.samples button:hover{background:#365b4f}
form{margin:21px 0 0;display:grid;grid-template-columns:1fr 30px 1fr minmax(140px,auto);gap:10px}
input[type=text]{min-width:0;width:100%;font-size:clamp(17px,2.4vw,25px);background:#193a32;font-family:Consolas,ui-monospace,monospace;border:1px solid #51776b;border-radius:12px;padding:15px 13px}
#opView{font-size:26px;text-align:center}
.cta{background:#caf7ac;color:#102e27;font-size:17px;padding:17px 24px;border-radius:12px;height:100%}
.cta:hover{background:#e2ffcf}
.samples{gap:7px;margin:12px 0 20px}
.samples button{font-size:13px;border:1px solid #426258;color:#d0e7dc;border-radius:8px;padding:5px 10px}
.small,small{font-size:14px;color:#516356}
.calc .small{color:#b9d1c7}
.answer{border-top:1px solid #395950;padding-top:16px}
#answer{font:600 clamp(26px,4.2vw,45px)/1.2 Consolas,ui-monospace,monospace;letter-spacing:-.028em;overflow-wrap:anywhere;display:block;color:#ceffb9;margin:6px 0 10px;min-height:34px}
#answer.off{color:#ffc795}
label.switch{display:inline-flex;align-items:center;gap:8px;cursor:pointer;line-height:1.4;color:#eedbc6;font-size:14px}
input[type=checkbox]{accent-color:#e2934c;width:17px;height:17px}
#alert{color:#ffd3a4;font-weight:600;font-size:15px}
#alert:empty{display:none}
#alert:not(:empty){margin-bottom:14px}
#slots{display:flex;overflow:auto;gap:5px;margin:14px 0 2px;padding:6px 3px 9px}
#slots button{min-width:43px;background:#f0f3ee;border:1px solid #dae1d7;border-radius:8px;color:#335443;line-height:1.3;padding:10px 6px;font:18px/1.4 ui-monospace,monospace}
#slots b{display:block;color:#192d21;margin-top:8px;border-top:1px solid #bac7b8;padding-top:5px}
#slots button:hover{background:#e3eedb}
#slots button[aria-pressed=true]{border-color:#23493b;background:#caf7ac;color:#152c20}
#slots button.source{box-shadow:inset 0 -4px 0 #e58b39}
#diagram{display:grid;grid-template-columns:1fr 1.05fr;gap:22px;align-items:center;margin-top:12px}
#chart{display:flex;align-items:end;gap:6px;height:100px;border-bottom:1px solid #d5dbd2;padding-bottom:0}
#chart span{flex:1;background:#c9d5cf;border-radius:4px 4px 0 0}
#chart span.hot{background:#227656}
#axis{display:flex;gap:6px;text-align:center}
#axis span{flex:1;font-size:13px}
#explain{margin-top:6px}
.stats{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px;margin:14px 0 0}
.stats article{background:#e3ebdf;border-radius:16px;padding:18px 22px}
.stats strong{font-size:clamp(24px,3.8vw,40px);font-weight:600;letter-spacing:-.04em;display:block}
.stats p{font-size:14px;color:#375443}
table{width:100%;font-size:15px;border-collapse:collapse;white-space:nowrap;margin:10px 0 14px;text-align:right;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #e6e9e3;padding:11px 9px}
th:first-child,td:first-child{text-align:left;padding-left:0}
th{font-size:12px;color:#536357;font-weight:650}
td:last-child{font-weight:650;color:#135f43}
.details{margin:10px 0 0}
.details p{margin:10px 0 0}
a{color:#215b44;text-underline-offset:3px}
summary{cursor:pointer;font-weight:650;padding:9px 0}
.note{padding:16px 18px;font-size:15px;margin-top:18px;background:#fff2df;border-left:3px solid #f1a75c;border-radius:0 9px 9px 0}
footer{margin:22px 0 0;color:#586b5b;font-size:13px}
@media(max-width:730px){main{width:94%}header{margin-top:14px}.label{letter-spacing:.8px;font-size:10px}h1{margin-top:22px}form{grid-template-columns:minmax(0,1fr) 22px minmax(0,1fr);gap:6px}.cta{grid-column:1/-1;padding:13px}nav button{padding:8px 9px;font-size:13px}.stats{grid-template-columns:1fr;gap:7px}.stats article{display:flex;align-items:center;gap:13px;padding:10px 16px}.stats strong{white-space:nowrap;min-width:98px;font-size:23px}#diagram{grid-template-columns:1fr}.samples button{font-size:12px}.card{border-radius:15px}#slots button{min-width:38px}#chart{height:92px}input[type=text]{padding:12px 8px}#answer{font-size:25px}}
</style></head>
<body><main>
<header><div class="flex"><svg width="35" height="29" viewBox="0 0 36 30" aria-hidden="true"><path d="M5 6L18 23 31 6M5 23 18 6 31 23" stroke="#1b6d50" stroke-width="2" fill="none"/><g fill="#18382b"><circle cx="5" cy="6" r="4"/><circle cx="5" cy="23" r="4"/><circle cx="31" cy="6" r="4"/><circle cx="31" cy="23" r="4"/></g><g fill="#6db768"><circle cx="18" cy="6" r="4"/><circle cx="18" cy="23" r="4"/></g></svg><span class="label">НПК · Эксперимент по переносу навыков</span></div><span class="pill">Локальная модель</span></header>
<h1>Арифметика внутри трансформера</h1>
<p class="lead">Из ответов Qwen получился файл на 311 байт. Программа установки превращает его в веса четырёх блоков. Введи свой пример и посмотри, как модель выбирает каждую цифру.</p>
<section class="card calc">
<div class="bar"><span class="eyebrow">01 &nbsp; Проверить модель</span>
<nav aria-label="Действие"><button data-op="+" aria-pressed="true">Сложить</button><button data-op="-" aria-pressed="false">Вычесть</button><button data-op="*" aria-pressed="false">Умножить</button></nav></div>
<form><input type="text" inputmode="numeric" id="a" maxlength="100" aria-label="Первое число" value="999999999999"><span id="opView">+</span><input type="text" inputmode="numeric" id="b" maxlength="100" aria-label="Второе число" value="1"><button class="cta" type="submit">Вычислить</button></form>
<div class="samples"><button id="s1">Длинный перенос</button><button id="s2">Заём через нули</button><button id="s3">Умножение на 9</button><button id="s4">Случайные 100 цифр</button></div>
<p id="alert" role="alert"></p>
<div class="answer"><div class="bar"><span class="eyebrow" id="title">Ответ модели</span><span id="ms" class="small"></span></div><output id="answer" aria-live="polite"></output>
<div class="bar"><p id="domain" class="small"></p><label class="switch"><input type="checkbox" id="mix">Перепутать веса первого блока</label></div>
</div></section>
<section class="card" id="inspect">
<div class="bar"><h2>Как получилась эта цифра?</h2><span class="eyebrow">02 &nbsp; Внутри модели</span></div>
<p class="small" style="margin-top:9px">Выбери столбец. Сверху показаны входные цифры, под чертой — ответ сети. Крайний левый разряд оставлен для переноса.</p>
<div id="slots"></div>
<div id="diagram"><div><h3 id="focus"></h3><p class="small" id="explain"></p></div><div><div id="chart" aria-label="Относительные оценки десяти цифр"></div><div id="axis"></div><div class="small">Оценки цифр перед выбором максимума</div></div></div>
</section>
<div class="stats">
<article><strong>5 651 / 6 912</strong><p>верных ответов Qwen на коротких примерах</p></article>
<article><strong>311 байт</strong><p>занимают коэффициенты и описание трёх действий</p></article>
<article><strong>228 / 228</strong><p>совпадений с эталоном у маленькой модели на этой странице</p></article>
</div>
<section class="card">
<h2>Что показали испытания</h2>
<p class="small" style="margin-top:10px">Первые три строки используют одни и те же 96 пятизначных примеров. После установки каждая из этих моделей прошла ещё 132 проверки на числах из 8, 32 и 100 цифр.</p>
<div style="overflow:auto"><table><thead><tr><th>Получатель</th><th>Без примеров</th><th>3 подсказки</th><th>128 нейронов</th><th>Новая схема</th></tr></thead>
<tbody><tr><td>SmolLM2 · 360M</td><td>1 / 96</td><td>5 / 96</td><td>0 / 96</td><td>96 / 96</td></tr>
<tr><td>Qwen2.5 · 0.5B</td><td>0 / 96</td><td>62 / 96</td><td>0 / 96</td><td>96 / 96</td></tr>
<tr><td>SmolLM2 · 1.7B</td><td>5 / 96</td><td>43 / 96</td><td>3 / 96</td><td>96 / 96</td></tr>
<tr><td>Mistral · 7B, 5 цифр</td><td>—</td><td>13 / 18</td><td>—</td><td>18 / 18</td></tr>
<tr><td>Mistral · 7B, 8 цифр</td><td>—</td><td>18 / 36</td><td>—</td><td>36 / 36</td></tr></tbody></table></div>
<p class="small">У Mistral отдельные свежие серии с неизменными весами после исправления проекции на словарь. Её файл вырос с 3,52 до 4,17 ГБ. Вариант с 128 нейронами использует проекции из последнего блока Qwen. У трёх исходных режимов обычный текстовый вход и последовательная генерация. Новая схема получает разряды по отдельности и выдаёт все цифры за один проход. Формат помогает ей справиться с задачей.</p>
<div class="note"><b>Главное ограничение.</b> Когда исходные блоки маленькой модели обнулили, а затем установили схему, она тоже прошла 228 проверок. Значит, для такой арифметики исходные языковые знания не требуются. Модель не научилась решать произвольные задачи из текста.</div>
<details class="details"><summary>Что именно извлекли из Qwen?</summary>
<p>Учитель решал примеры с трёх- и четырёхзначными операндами. Для умножения вторым числом была одна цифра от 2 до 9. Из ответов регрессия восстановила по 100 коэффициентов на действие. Никаких эталонных ответов при подборе коэффициентов не использовали. Для установки получателю примеры не нужны.</p>
<p>В эксперименте заранее заданы десятичную систему, выравнивание разрядов и механизм переноса. Получившиеся коэффициенты задают локальное правило. Если перепутать соответствие вопросов и ответов учителя до извлечения правила, автономный декодер решает 0 из 9 864 проверок. С исходным соответствием он решает все 9 864.</p>
</details>
<details class="details"><summary>Что запускается на этой странице?</summary>
<p>В страницу встроены 2 956 ненулевых параметров из файла весов четырёхслойной Llama. В полном файле 761 472 параметра, он занимает 1 526 984 байта. Браузер вычисляет внимание, проекции и выходные оценки в JavaScript. Здесь используются числа с плавающей точкой и исходные значения весов BF16. Сеть не обращается к внешним сервисам.</p>
<p>Числа подаются справа налево парами отдельных токенов. Умножение повторяет правый операнд для каждого столбца. Алгоритм выравнивания определён заранее. Первый блок вычисляет представление вклада столбца, второй обрабатывает соседние разряды, третий определяет перенос, четвёртый формирует ответы. При включении переключателя меняется порядок каналов первой выходной проекции.</p>
</details>
<details class="details"><summary>На что опирается исследование?</summary>
<p>Близкие работы — <a href="https://aclanthology.org/2025.findings-acl.146/" target="_blank" rel="noopener">Tracr-Injection</a> и <a href="https://arxiv.org/abs/2611.26450" target="_blank" rel="noopener">A CPU Inside an LLM</a>. Интерес этого эксперимента в том, как из коротких и часто ошибочных ответов получить правило, которое можно проверить на длинных числах.</p>
</details></section>
<footer>Локальный эксперимент · оперативные данные в браузере никуда не отправляются. Результаты отдельных тестов и код воспроизведения лежат в архиве исследования.</footer>
</main><script>
const model=/*MODEL*/;
/*FORWARD*/
const el=id=>document.getElementById(id);
let op='+',current=[],sel=0;
function select(pos) {
  sel=pos;
  const r=current[pos];
  for(let button of el('slots').children){
    const j=Number(button.dataset.j);
    button.setAttribute('aria-pressed',j===pos);
    button.classList.toggle('source',r.origin>0 && j===r.origin-1 && j!==pos);
  }
  el('focus').textContent='Разряд '+(pos+1)+' справа. Выбрана цифра '+r.digit;
  el('explain').textContent=(r.origin>0?'В третьем блоке сеть сильнее всего учитывает столбец № '+r.origin+' справа. Он отмечен оранжевой линией.':'Сеть обращается к маркеру начала числа. Начальный перенос равен нулю.')+' Столбики справа показывают, как сеть оценила каждую цифру. Высота приведена к единому масштабу.';
  el('axis').replaceChildren();el('chart').replaceChildren();
  const low=Math.min(...r.z),diff=Math.max(...r.z)-low;
  for(let d=0;d<10;d++){
    const bar=document.createElement('span');bar.style.height=(3+94*(r.z[d]-low)/(diff||1))+'%';
    if(String(d)===r.digit)bar.className='hot';
    bar.title='Цифра '+d+' · '+r.z[d].toFixed(2);el('chart').append(bar);
    let s=document.createElement('span');s.textContent=d;el('axis').append(s);
  }
}
function compute(){
  let a=el('a').value.trim(),b=el('b').value.trim(),mixed=el('mix').checked;
  el('alert').textContent='';
  const error=(!/^[0-9]{1,100}$/.test(a)||!/^[0-9]{1,100}$/.test(b))?'Введи два целых неотрицательных числа длиной до 100 цифр.':(op==='*'&&!/^[2-9]$/.test(b))?'Для умножения справа нужна одна цифра от 2 до 9.':(op==='-'&&a.padStart(100,'0')<b.padStart(100,'0'))?'Первое число должно быть не меньше второго.':'';
  el('answer').classList.toggle('off',mixed);
  el('title').textContent=mixed?'Ответ с перемешанными весами':'Ответ модели';
  el('domain').textContent=op==='*'?'Слева до 100 цифр. Справа одна цифра от 2 до 9.':op==='-'?'До 100 цифр. Разность должна быть неотрицательной.':'Два неотрицательных числа до 100 цифр.';
  el('inspect').hidden=!!error;
  if(error){el('answer').textContent='—';el('alert').textContent=error;el('ms').textContent='';return;}
  const t=performance.now(),p=forward(a,op,b,mixed);
  el('answer').textContent=p.answer;
  el('ms').textContent=(performance.now()-t).toFixed(1)+' мс · 4 блока';
  current=p.rows;
  el('slots').replaceChildren();
  for(let r of [...current].reverse()){
    const btn=document.createElement('button');btn.dataset.j=r.pos;
    btn.setAttribute('aria-label','Разряд '+(r.pos+1)+' справа');
    btn.innerHTML=r.left+'<br>'+r.right+'<b>'+r.digit+'</b>';
    btn.onclick=()=>select(r.pos);el('slots').append(btn);
  }
  el('slots').scrollLeft=0;select(current.length-1);
}
function choose(next){
  op=next;el('opView').textContent=({'+':'+','-':'−','*':'×'})[op];
  document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.op===op));
}
function preset(a,o,b){el('a').value=a;el('b').value=b;choose(o);compute();}
document.querySelectorAll('nav button').forEach(btn=>btn.onclick=()=>{
 choose(btn.dataset.op);let a=el('a').value,b=el('b').value;
 if(op==='*'&&!/^[2-9]$/.test(b))el('b').value='9';
 if(op==='-'&&a.padStart(100,'0')<b.padStart(100,'0')){el('a').value=b;el('b').value=a;}
 compute();
});
el('mix').onchange=compute;
el('s1').onclick=()=>preset('9'.repeat(12),'+','1');
el('s2').onclick=()=>preset('1'+'0'.repeat(16),'-','37');
el('s3').onclick=()=>preset('9876543210123456789','*','9');
el('s4').onclick=()=>{
 const random=()=>Array.from({length:100},(_,j)=>String(Math.floor(Math.random()*(j?10:9))+(j?0:1))).join('');
 let a=random(),b=op==='*'?'7':random();
 if(op==='-'&&a<b)[a,b]=[b,a];
 preset(a,op,b);
};
document.querySelector('form').onsubmit=e=>{e.preventDefault();compute();};
for(const id of ['a','b'])el(id).oninput=()=>{el('answer').textContent='—';el('inspect').hidden=true;el('ms').textContent='';el('alert').textContent='';};
compute();
</script></body></html>
