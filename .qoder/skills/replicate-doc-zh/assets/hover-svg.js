// Hover-enhance an inlined interactive SVG (original fetches the .svg, which fails on file://).
// __NAME__ is substituted per widget at build time.
(function () {
  var name = '__NAME__';
  var container = document.getElementById('svg-' + name);
  var info = document.getElementById('svg-' + name + '-info');
  if (!container || !info) return;
  var svg = container.querySelector('svg');
  if (!svg) return;
  var NS = 'http://www.w3.org/2000/svg';
  var style = document.createElementNS(NS, 'style');
  style.textContent = [
    'path[data-element-type]{transition:all .3s;cursor:pointer}',
    'path[data-element-type="layer"]:hover{fill:#b197fc !important;transform:translate(0,-2px)}',
    'path[data-element-type="layer-updated"]:hover{fill:rgb(103,56,244) !important;transform:translate(0,-2px)}',
    'path[data-element-type="gradient"]:hover{fill:#f06595 !important;transform:translate(0,-2px)}',
    'path[data-element-type="forward"]:hover{stroke:#0c8599 !important;stroke-width:4 !important}',
    'path[data-element-type="backward"]:hover{stroke:#e8590c !important;stroke-width:4 !important}',
    'path[data-element-type="optimization"]:hover{stroke:#087f5b !important;stroke-width:4 !important}'
  ].join('\n');
  svg.insertBefore(style, svg.firstChild);
  [['#d0bfff', 'layer'], ['#9775fa', 'layer-updated'], ['#f783ac', 'gradient']].forEach(function (pair) {
    svg.querySelectorAll('path[fill="' + pair[0] + '"]').forEach(function (node, i) {
      node.setAttribute('data-element-id', pair[1] + '-' + i);
      node.setAttribute('data-element-type', pair[1]);
    });
  });
  [['#15aabf', 'forward'], ['#fd7e14', 'backward'], ['#099268', 'optimization']].forEach(function (pair) {
    svg.querySelectorAll('path[stroke="' + pair[0] + '"]').forEach(function (node, i) {
      node.setAttribute('data-element-id', pair[1] + '-' + i);
      node.setAttribute('data-element-type', pair[1]);
    });
  });
  svg.setAttribute('width', '100%');
  svg.setAttribute('height', '100%');
  svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
  var descriptions = {
    layer: 'Neural Network Layer',
    'layer-updated': 'Neural Network Layer (updated)',
    gradient: 'Gradient Update Layer',
    forward: 'Forward Pass Connection',
    backward: 'Backward Pass Connection',
    optimization: 'Optimization Step'
  };
  var idle = 'Hover over the network elements to see their details';
  container.addEventListener('mouseover', function (e) {
    var t = e.target;
    if (t.tagName && t.tagName.toLowerCase() === 'path' && t.hasAttribute('data-element-id')) {
      var type = t.getAttribute('data-element-type');
      info.textContent = 'Hovering over: ' + (descriptions[type] || type) + ' (' + t.getAttribute('data-element-id') + ')';
    }
  });
  container.addEventListener('mouseout', function () { info.textContent = idle; });
})();