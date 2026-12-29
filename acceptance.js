// All observations are embedded by docs_hook.py. No connection is required.
(() => {
  const view = document.querySelector('.ifsim-paths');
  if (!view) return;
  const rows = JSON.parse(view.dataset.rows);
  const settings = JSON.parse(view.dataset.settings);
  const options = view.querySelector('details code');
  const captions = {
    defaults:'旧版默认', priced:'自动计价', kernel:'单次发射', host:'主机调度',
    arena:'新增显存分配', hardware:'硬件感知', quant:'FP8 精度', cta:'CTA 驻留',
    paged:'分页 Attention', cuda:'CUDA Graph 私有池', auto_prefix:'前缀命中',
    vision:'视觉输入', lora:'LoRA 适配器', sampling:'旧版输出路径',
    speculation:'投机验证', layers:'逐层架构', graph:'自定义执行图',
    formats:'格式转换', lifetime:'静态生命周期', locality:'局部性', pipeline:'同步流水',
    network:'静态网络流', no_fusion:'关闭融合', no_events:'关闭事件计价',
    no_transactions:'关闭访存事务', no_buffering:'关闭缓冲', no_network:'关闭网络计价',
    sidecar:'独立理论报告', tensors:'张量依赖', ledger:'事件收费', shadow:'影子回放',
    cache_state:'冷启动缓存', staged:'分段流水', joint:'融合和 Tile 联合选型',
    operators:'算子内部步骤', access:'细粒度访问', timeline:'资源时间线',
    reserved:'保守预留', simultaneous:'同时驻留', paths:'多跳链路', feedback:'同步采样',
    snapshots:'状态快照', control:'弹性决策', billing:'功率和成本', exact:'逐位置 Decode',
    combo:'联合配置', charged_timeline:'收费与资源时间线', host_stream:'分组交付'
  };
  if (view.dataset.version === '222') {
    Object.assign(captions, {sampling:'输出路径',lifetime:'工作区生命周期',pipeline:'微批计划',network:'显式网络流'});
  }
  const policy = view.querySelector('[name="policy"]');
  const path = view.querySelector('[name="path"]');
  const list = view.querySelector('tbody');
  const notes = view.querySelector('output');
  const mobile = document.createElement('div');
  mobile.className = 'path-values';
  view.insertBefore(mobile,view.querySelector('.path-scroll'));
  const labels = {
    static: '静态', continuous: '连续批次', stream: '不排空 PP', open: '开放流量',
    pd: 'PD 请求', open_pd: '开放 PD', prefix: '前缀池', agent: 'Agent'
  };
  const names = {
    ttft_ms: 'TTFT', tpot_ms: 'TPOT', peak_gib: '显存',
    elapsed_ms: '总时长', output_tps: '输出吞吐'
  };
  const fixes = {
    still_unsupported: '两版均受限', unchanged: '数值相同',
    newly_supported: '新增支持', new_test: '新增测试'
  };
  const reasons = {
    'experiment requires static Planner inputs': '该 experiment 配置要求静态输入。',
    'streaming supports architecture, speculation and pipeline': '此流式入口只接受逐层架构、投机和流水线配置。',
    'parent and child must share a cache namespace': '图像改变了父子请求的缓存命名空间。',
    'missing or incompatible parent': '父节点缺失或与本轮缓存身份不兼容。'
  };
  const fmt = value => value === '' ? '—' :
    Number(value).toLocaleString('zh-CN', {maximumSignificantDigits: 7});
  const changes = fields => fields.split('|').map(k => names[k] || k).join('、');
  for (const label of new Set(rows.map(r => r.setting))) {
    policy.add(new Option((captions[label] || '设置') + ' · ' + label, label));
  }
  for (const [key, label] of Object.entries(labels)) path.add(new Option(label, key));
  policy.value = view.dataset.version === '222' ? 'sampling' : 'cta';
  path.value = view.dataset.version === '222' ? 'open_pd' : 'static';

  function show() {
    const all = rows.filter(r => r.setting === policy.value);
    list.replaceChildren();
    options.textContent = JSON.stringify(settings[policy.value], null, 2);
    for (const r of all) {
      const tr = document.createElement('tr');
      const state = r.status === 'legacy' ? '旧 API' :
        r.status === 'unsupported' ? '受限' : r.setting === 'priced' ? '基准' :
          changes(r.changed) || '数值相同';
      const label = r.resolved ? r.resolved + ' 原受限 · ' + state : state;
      const diff = fixes[r.vs_v2828] || changes(r.vs_v2828);
      for (const value of [labels[r.route], label, diff, fmt(r.ttft_ms),
        fmt(r.tpot_ms), fmt(r.output_tps), fmt(r.peak_gib)]) {
        const cell = document.createElement('td');
        cell.textContent = value;
        tr.appendChild(cell);
      }
      if (r.route === path.value) tr.className = 'chosen';
      list.appendChild(tr);
    }
    const row = all.find(r => r.route === path.value);
    mobile.replaceChildren();
    if (row.status !== 'unsupported') {
      for (const [name,value] of [
        ['TTFT',fmt(row.ttft_ms)+' ms'],['TPOT',fmt(row.tpot_ms)+' ms'],
        ['输出',fmt(row.output_tps)+' Token/s'],['显存',fmt(row.peak_gib)+' GiB']
      ]) {
        const field = document.createElement('div');
        const label = document.createElement('b');
        label.textContent = name;
        field.append(label,document.createElement('br'),value);
        mobile.appendChild(field);
      }
    }
    const heading = labels[row.route] + ' · ' + policy.value + '　';
    if (row.status === 'unsupported') {
      notes.textContent = heading + (reasons[row.reason] || row.reason);
    } else if (row.status === 'legacy') {
      notes.textContent = heading + '关闭精细计价，用来核对原有 API 的结果。';
    } else {
      const info = row.request_count + ' 个请求，' + row.tokens +
        ' 个 Token，' + row.memory_entries + ' 条显存记录，' + row.external +
        ' 个无来源提交。';
      notes.textContent = heading + info + '本次记录的能力包括 ' +
        row.applied.split('|').join('、') + '。';
      if (row.resolved) notes.textContent += ' ' + row.resolved + ' 的反例已拒绝，原因为 ' + row.negative + '。';
    }
  }
  for (const select of [policy,path]) select.addEventListener('change',show);
  show();
})();
