import { toGray, preprocess } from './preprocess.js';

const $ = id => document.getElementById(id);
const show = (id, on) => { $(id).hidden = !on; };
let input = null, worker = null, turn = 0, busy = false;

function problem(text) { $('problem').textContent = text; show('problem', !!text); }
function clearAnswer() { turn++; busy = false; $('run').disabled = false; show('answer', false); show('wait', false); problem(''); }

async function open(file) {
  clearAnswer();
  if (!file) return;
  let picture;
  try { picture = await createImageBitmap(file, { colorSpaceConversion: 'none' }); }
  catch { return problem('This file can’t be opened as a picture. Use a PNG or JPG. DICOM files need converting first.'); }
  const { width, height } = picture;
  if (Math.min(width, height) < 200) return problem(`This picture is only ${width} × ${height} pixels, which is too small to show the bones.`);
  if (width * height > 40e6) return problem('This picture is too large. Use one under 40 million pixels.');
  const canvas = new OffscreenCanvas(width, height), pen = canvas.getContext('2d', { willReadFrequently: true });
  pen.fillRect(0, 0, width, height); pen.drawImage(picture, 0, 0);
  const { gray, coloured } = toGray(pen.getImageData(0, 0, width, height).data);
  if (coloured > 0.05) return problem('This looks like a colour picture, not an X-ray. Choose a gray hand X-ray.');
  input = preprocess(gray, width, height).pixels;
  const seen = $('seen').getContext('2d'), image = seen.createImageData(512, 512);
  input.forEach((v, i) => image.data.set([v, v, v, 255], i * 4));
  seen.putImageData(image, 0, 0);
  show('seen', true); show('empty', false); show('swap', true);
  $('sure').checked = false;
  start().postMessage({ type: 'load' }); // begin the download while they choose the sex
}

function start() {
  if (worker) return worker;
  worker = new Worker('./worker.js', { type: 'module' });
  worker.onerror = () => { worker = null; if (busy) fail('The model could not start in this browser. Try an up-to-date Chrome, Edge, Firefox or Safari.'); };
  worker.onmessage = ({ data }) => {
    if (data.type === 'progress') {
      $('bar').value = data.got / data.total;
      $('stage').textContent = data.got < data.total ? `Downloading the model: ${Math.round(data.got / 1e6)} of ${Math.round(data.total / 1e6)} MB` : 'Starting the model';
    } else if (data.type === 'ready') { $('bar').removeAttribute('value'); $('stage').textContent = 'Reading the X-ray'; }
    else if (data.type === 'error') { if (busy) fail(data.message); }
    else if (data.id === turn) answer(data.months);
  };
  return worker;
}

function fail(text) { busy = false; $('run').disabled = false; show('wait', false); problem(text); }

function answer(months) {
  busy = false; $('run').disabled = false; show('wait', false);
  const whole = Math.round(months), years = Math.floor(whole / 12), rest = whole % 12;
  const s = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;
  $('age').textContent = `${s(years, 'year')} ${s(rest, 'month')}`;
  $('months').textContent = `Estimated bone age: ${s(whole, 'month')}. Not a clinical assessment.`;
  const at = m => Math.min(100, Math.max(0, m / 228 * 100));
  $('pin').style.left = at(months) + '%';
  $('range').style.left = at(months - 12) + '%';
  $('range').style.width = at(months + 12) - at(months - 12) + '%';
  show('answer', true);
}

$('file').onchange = e => { open(e.target.files[0]); e.target.value = ''; };
$('swap').onclick = () => $('file').click();
$('drop').ondragover = e => { e.preventDefault(); $('drop').classList.add('over'); };
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = e => { e.preventDefault(); $('drop').classList.remove('over'); open(e.dataTransfer.files[0]); };
for (const box of document.querySelectorAll('[name=sex],#sure')) box.onchange = clearAnswer;
$('form').onsubmit = e => {
  e.preventDefault();
  const sex = document.querySelector('[name=sex]:checked')?.value;
  if (!input) return problem('Choose an X-ray first.');
  if (!sex) return problem('Choose girl or boy.');
  if (!$('sure').checked) return problem('Check the picture, then tick the box to confirm it is a left-hand X-ray.');
  clearAnswer();
  busy = true; $('run').disabled = true; show('wait', true);
  start().postMessage({ type: 'run', id: turn, pixels: input, sex });
};
