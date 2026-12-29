// The grid is generated from the checked-in Planner CSV at documentation build time.
(() => {
  const lab = document.querySelector('.slo-lab');
  if (!lab) return;
  const grids = JSON.parse(lab.dataset.grid);
  const mode = lab.querySelector('#slo-mode');
  const latency = lab.querySelector('#slo-latency');
  const policy = lab.querySelector('#slo-policy');
  function selection() {
    return mode ? grids[(policy?.value || '') + mode.value] : grids;
  }
  let data = selection();
  const formats = Object.keys(data);
  const first = lab.querySelector('#slo-first');
  const next = lab.querySelector('#slo-next');
  const axis = lab.querySelector('#slo-axis');
  const pick = lab.querySelector('#slo-index');
  const chart = lab.querySelector('svg');
  const size = data.bf16.length;
  pick.max = size;

  const number = (v, d = 2) => v.toLocaleString('en-US', {
    minimumFractionDigits: d, maximumFractionDigits: d
  });
  function status(p) {
    const misses = [];
    if (p.ttft > first.valueAsNumber) misses.push('TTFT');
    const name = latency ? latency.value : 'tpot';
    if (p[name] > next.valueAsNumber) misses.push(name.toUpperCase());
    return misses.join('、');
  }
  function write(container, tag, value) {
    const el = document.createElement(tag);
    el.textContent = value;
    container.appendChild(el);
  }
  function svg(tag, attrs, text, parent = chart) {
    const el = document.createElementNS(chart.namespaceURI, tag);
    for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
    if (text != null) el.textContent = text;
    parent.appendChild(el);
    return el;
  }

  function render() {
    data = selection();
    const n = pick.valueAsNumber;
    const metric = axis.value;
    const narrow = lab.clientWidth < 520;
    const width = narrow ? 390 : 720;
    const pad = narrow ? 57 : 70;
    const bottom = 251;
    const x = i => pad + (i-1) * (width-pad-16) / (size-1);
    const ceiling = Math.max(...Object.values(data).flat().map(d => d[metric]));
    const base = Math.pow(10, Math.floor(Math.log10(ceiling/4)));
    const step = Math.ceil(ceiling / (4*base)) * base;
    const y = v => bottom - 210 * v / (step*4);
    const cap = { ttft: first.valueAsNumber, [latency ? latency.value : 'tpot']: next.valueAsNumber }[metric];
    const valid = [first, next].every(i => Number.isFinite(i.valueAsNumber) && i.valueAsNumber>=0);
    chart.replaceChildren();
    chart.setAttribute('viewBox','0 0 '+width+' 295');
    lab.querySelector('#slo-number').textContent = n;
    lab.querySelector('#slo-count').textContent = '（'+10*n+' 个请求）';
    for (const q of formats) {
      const best = lab.querySelector('.slo-best .slo-'+q);
      const detail = lab.querySelector('.slo-detail .slo-'+q);
      best.replaceChildren();
      detail.replaceChildren();
      write(best,'strong',q.toUpperCase());
      if (!valid) {
        write(best,'span','请填写非负时延上限');
        continue;
      }
      const feasible = data[q].filter(p => !status(p));
      const top = feasible.reduce((a,p) => !a || a.output < p.output ? p : a, null);
      if (top) {
        write(best,'b',number(top.output)+' Token/s');
        write(best,'span','最高达标输出位于并发 '+top.c+'，共 '+feasible.length+' 档达标');
        if (policy) write(best,'span','最大达标并发 '+feasible[feasible.length-1].c);
      } else {
        write(best,'span','网格内无达标方案');
      }
      const p = data[q][n-1];
      const reason = status(p);
      write(detail,'strong',q.toUpperCase()+' · '+(reason ? reason+' 超限' : '达标'));
      write(detail,'span','TTFT  '+number(p.ttft,3)+' ms');
      write(detail,'span','TPOT  '+number(p.tpot,3)+' ms');
      if (p.itl != null) write(detail,'span','最大 ITL  '+number(p.itl,3)+' ms');
      write(detail,'span','输入  '+number(p.input)+' Token/s');
      write(detail,'span','输出  '+number(p.output)+' Token/s');
      write(detail,'span','显存  '+number(p.peak)+' GiB');
      if (policy?.value) {
        const ref = grids[mode.value][q][n-1];
        const delta = (x, d) => (x > 0 ? '+' : '') + number(x, d);
        write(detail,'span','相对同并发默认值');
        write(detail,'span','TTFT  '+delta(p.ttft-ref.ttft,3)+' ms');
        write(detail,'span','输出  '+delta(100*(p.output/ref.output-1),2)+'%');
      }
    }
    chart.hidden = !valid;
    chart.style.display = valid ? 'block' : 'none';
    if (!valid) return;
    svg('text',{x:pad,y:18},axis.selectedOptions[0].text);
    for (let i=0; i<=4; ++i) {
      svg('line',{x1:pad,x2:width-16,y1:y(i*step),y2:y(i*step),class:'slo-grid'});
      svg('text',{x:pad-9,y:y(i*step)+5,'text-anchor':'end'},number(i*step,0));
    }
    const ticks = new Set([1,size]);
    for (let i=4; i<size-1; i+=4) ticks.add(i);
    for (const i of ticks) svg('text',{x:x(i),y:276,'text-anchor':'middle'},i);
    if (cap != null && cap<=4*step) {
      svg('line',{x1:pad,x2:width-16,y1:y(cap),y2:y(cap),class:'slo-limit'});
      svg('text',{x:width-16,y:y(cap)-6,'text-anchor':'end'},'上限 '+cap);
    }
    svg('line',{x1:x(n),x2:x(n),y1:34,y2:bottom,class:'slo-pointer'});
    for (const q of formats) {
      const g = svg('g',{class:'slo-'+q});
      let last;
      for (const p of data[q]) {
        if (last) {
          svg('line',{x1:x(last.c),y1:y(last[metric]),x2:x(p.c),y2:y(p[metric]),
            'stroke-dasharray':status(p)||status(last)?'4,3':'none'},null,g);
        }
        const point=svg('circle',{cx:x(p.c),cy:y(p[metric]),r:n===p.c ? 5.5 : (narrow?2.4:3.2),
          fill:status(p)?'var(--md-default-bg-color)':'var(--series)'},null,g);
        svg('title',{},q.toUpperCase()+' · 并发 '+p.c+' · '+number(p[metric],3),point);
        last=p;
      }
    }
  }
  chart.addEventListener('click', e => {
    const rect = chart.getBoundingClientRect();
    const w = chart.viewBox.baseVal.width;
    const pad = w===390 ? 57 : 70;
    pick.value = Math.round(1+((e.clientX-rect.left)*w/rect.width-pad)*(size-1)/(w-pad-16));
    render();
  });
  lab.querySelector('#slo-reset').addEventListener('click', () => {
    if (mode) mode.value = 'hardware_aware';
    if (latency) latency.value = 'tpot';
    if (policy) policy.value = '';
    first.value = 2000; next.value = 30; axis.value='output'; pick.value=mode ? 7 : 9; render();
  });
  for (const control of [first,next,axis,pick,mode,latency,policy]) {
    if (control) control.addEventListener('input',render);
  }
  window.addEventListener('resize',render);
  render();
})();
