{ // Drawing and charts. Every number comes from PROGRESS.md, Stage 7.
  // Each finger: metacarpal base, then the end of each bone, then bone half-widths.
  const fingers = [
    [[238, 474], [186, 372], [158, 292], [142, 244], [132, 208], 13],
    [[268, 462], [246, 338], [226, 236], [212, 168], [204, 122], 14],
    [[302, 456], [302, 324], [300, 208], [299, 130], [299, 80], 15],
    [[338, 462], [356, 334], [372, 228], [382, 158], [388, 112], 15],
    [[374, 486], [434, 408], [476, 336], [500, 282], null, 16],
  ];
  const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
  const bone = (a, b, w) => { // narrow in the middle, wide at the ends
    const l = Math.hypot(b[0] - a[0], b[1] - a[1]), n = [-(b[1] - a[1]) / l, (b[0] - a[0]) / l];
    const p = (t, k) => { const q = lerp(a, b, t); return (q[0] + n[0] * w * k).toFixed(1) + ' ' + (q[1] + n[1] * w * k).toFixed(1); };
    return `M${p(0, 1)}C${p(.25, .55)} ${p(.7, .5)} ${p(.93, .8)}Q${p(1.05, .5)} ${p(1.05, 0)}Q${p(1.05, -.5)} ${p(.93, -.8)}C${p(.7, -.5)} ${p(.25, -.55)} ${p(0, -1)}Q${p(-.03, 0)} ${p(0, 1)}Z`;
  };
  let flesh = '', bones = '';
  fingers.forEach((f, k) => {
    const w = f[5], joints = f.slice(0, 5).filter(Boolean);
    const tip = joints.at(-1), before = joints.at(-2);
    flesh += `<path d="M${joints.map(j => j.join(' ')).join('L')}L${lerp(before, tip, 1.12).join(' ')}" stroke-width="${w * 3.9}"/>`;
    for (let i = 0; i < joints.length - 1; i++) {
      const a = joints[i], b = joints[i + 1], size = w * (1 - i * .16);
      bones += `<path d="${bone(lerp(a, b, i || k === 4 ? .15 : .03), lerp(a, b, .93), size)}"/>`;
      if (i || k === 4) { // the cap of bone below the growth plate
        const c = lerp(a, b, .075), turn = Math.atan2(b[1] - a[1], b[0] - a[0]) * 180 / Math.PI + 90;
        bones += `<ellipse cx="${c[0]}" cy="${c[1]}" rx="${size * .92}" ry="${size * .24}" transform="rotate(${turn} ${c[0]} ${c[1]})"/>`;
      }
    }
  });
  const wrist = [[262, 500, 19, 16], [298, 494, 17, 22], [334, 500, 16, 14], [364, 516, 15, 13], [258, 534, 15, 13], [296, 540, 19, 15], [336, 540, 18, 14]];
  bones += wrist.map(([x, y, a, b], i) => `<ellipse cx="${x}" cy="${y}" rx="${a}" ry="${b}" transform="rotate(${i * 23 % 50 - 20} ${x} ${y})"/>`).join('');
  bones += '<ellipse cx="330" cy="574" rx="37" ry="8"/><path d="M291 590Q330 582 370 590C364 622 356 660 356 710H306C308 660 300 622 291 590Z"/><ellipse cx="250" cy="582" rx="17" ry="6"/><path d="M230 598Q250 590 271 598C267 625 264 660 266 710H234C236 660 235 625 230 598Z"/>';
  document.getElementById('hand').innerHTML = `<defs>
    <radialGradient id="g"><stop offset="0" stop-color="#1d6067"/><stop offset="1" stop-color="#06181b" stop-opacity="0"/></radialGradient>
    <linearGradient id="b" x2="1" y2=".3"><stop offset="0" stop-color="#f4fffd"/><stop offset=".5" stop-color="#a9d2cf"/><stop offset="1" stop-color="#e2f7f4"/></linearGradient>
    <filter id="s"><feGaussianBlur stdDeviation="5"/></filter></defs>
    <ellipse cx="300" cy="380" rx="300" ry="360" fill="url(#g)"/>
    <g stroke="#3f8287" fill="none" stroke-linecap="round" stroke-linejoin="round" filter="url(#s)" opacity=".62">${flesh}</g>
    <path d="M188 372Q206 326 246 326H356Q392 334 412 400Q410 480 392 530Q384 600 396 715H208Q222 600 212 530Q190 450 188 372Z" fill="#3f8287" opacity=".55" filter="url(#s)"/>
    <g fill="url(#b)" stroke="#f4fffd" stroke-width="1.2">${bones}</g>
    <g stroke="#ff7a59" stroke-width="2.5" fill="none"><path d="M383 217H452"/><path d="M382 528H440"/><path d="M372 640H440"/></g>
    <text x="460" y="222">Growth plate</text><text x="448" y="533">Wrist bones</text><text x="448" y="645">Forearm</text>
    <g transform="translate(60 560) rotate(-6)"><rect width="74" height="96" rx="8" fill="#0d2b30"/><path d="M26 22V72H52" fill="none" stroke="#fff" stroke-width="12"/></g>`;

  document.getElementById('bars').innerHTML = [
    ['Always guess the average age', 33.99], ['Guess the average for the child’s sex', 32.72],
    ['Model with the X-ray only', 8.11], ['Model with the X-ray and sex', 6.38, 'us']
  ].map(([name, v, c = '']) => `<div class="${c}"><p>${name}</p><div><i style="width:${v / 34 * 86}%"></i><b>${v.toFixed(1)}</b></div></div>`).join('');
  document.getElementById('ages').innerHTML = [
    ['Under 2 years', 24, 8.66, 5.46, 12.26, 1], ['2 to 5 years', 101, 7.04, 5.96, 8.12], ['5 to 8 years', 244, 7.05, 6.33, 7.78],
    ['8 to 11 years', 379, 7.44, 6.80, 8.10], ['11 to 14 years', 543, 5.42, 5.00, 5.84], ['14 to 17 years', 119, 4.59, 3.94, 5.28], ['Over 17 years', 15, 9.28, 4.91, 14.63, 1]
  ].map(([name, n, v, low, high, hard]) => `<div class="${hard ? 'hard' : ''}"><span>${name}<small>${n} X-rays</small></span><div class="track"><i style="width:${v / 15 * 100}%"></i><u style="left:${low / 15 * 100}%;width:${(high - low) / 15 * 100}%"></u></div><b>${v.toFixed(2)}</b></div>`).join('');
}
