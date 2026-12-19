// Hand-rolled SVG renderer for the dashboard's P&L equity charts.
// Pure rendering — no fetches, no htmx, no page state. Colors and type come
// from the design tokens via the .pchart-* rules in dashboard.css.
//
// PrinterChart.render(container, {
//     height,             // optional px; default container.clientHeight || 300
//     series: [{
//         points,         // [{t: epoch seconds, v: number}], sorted ascending
//         kind,           // 'area' | 'line'
//         variant,        // 'accent' | 'bench' — token-themed via CSS classes
//         color,          // literal color (compare palette); wins over variant
//         label,          // tooltip/legend text (untrusted — always textContent)
//     }],
//     legend,             // true: swatch legend row above the plot
// }) -> { destroy() }
var PrinterChart = (function() {
    'use strict';

    var SVG_NS = 'http://www.w3.org/2000/svg';
    var MARGIN_TOP = 8;
    var MARGIN_LEFT = 8;
    var MARGIN_BOTTOM = 20;
    var Y_LABEL_PAD = 8;      // gap between plot edge and y-axis labels
    var X_TICK_TARGET_PX = 90;
    var X_TICK_DENSITY_CAP = 1.25;  // at most this many times the target tick count
    var X_LABEL_GAP = 16;     // min px between neighbouring x labels
    var Y_TICK_TARGET = 5;
    var _gradientSeq = 0;     // gradient ids are document-global — keep them unique

    function svgEl(tag, attrs) {
        var el = document.createElementNS(SVG_NS, tag);
        for (var k in attrs) el.setAttribute(k, attrs[k]);
        return el;
    }

    function fmtUsd(value, digits) {
        if (digits === undefined) digits = 2;
        var abs = Math.abs(value).toLocaleString(undefined, {
            minimumFractionDigits: digits,
            maximumFractionDigits: digits,
        });
        return value < 0 ? '-$' + abs : '$' + abs;
    }

    // ── Domains and ticks ────────────────────────────────────────────────────

    function extents(seriesList) {
        var tMin = Infinity, tMax = -Infinity, vMin = Infinity, vMax = -Infinity;
        seriesList.forEach(function(s) {
            s.points.forEach(function(p) {
                if (p.t < tMin) tMin = p.t;
                if (p.t > tMax) tMax = p.t;
                if (p.v < vMin) vMin = p.v;
                if (p.v > vMax) vMax = p.v;
            });
        });
        if (tMin === tMax) { tMin -= 3600; tMax += 3600; }
        if (vMin === vMax) {
            var vPad = Math.max(1, Math.abs(vMin) * 0.1);
            vMin -= vPad; vMax += vPad;
        }
        var span = vMax - vMin;
        return { tMin: tMin, tMax: tMax, vMin: vMin - span * 0.05, vMax: vMax + span * 0.05 };
    }

    // Clean 1/2/5 × 10^k steps, the nearest to the target (so never fewer than
    // 3 ticks); ticks are step multiples, so $0 lands on a gridline whenever it's
    // in range (curves are rebased to $0 at window start).
    function valueTicks(vMin, vMax) {
        var raw = (vMax - vMin) / Y_TICK_TARGET;
        var mag = Math.pow(10, Math.floor(Math.log10(raw)));
        var norm = raw / mag;
        var step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
        var values = [];
        for (var v = Math.ceil(vMin / step) * step; v <= vMax; v += step) {
            values.push(Math.abs(v) < step / 2 ? 0 : v);  // absorb float drift at zero
        }
        return { values: values, step: step };
    }

    // Time steps aligned to local-time boundaries (the asof labels are local too).
    var TIME_STEPS = [
        { unit: 'minute', n: 5 }, { unit: 'minute', n: 15 }, { unit: 'minute', n: 30 },
        { unit: 'hour', n: 1 }, { unit: 'hour', n: 2 }, { unit: 'hour', n: 3 },
        { unit: 'hour', n: 6 }, { unit: 'hour', n: 12 },
        { unit: 'day', n: 1 }, { unit: 'day', n: 2 }, { unit: 'day', n: 7 }, { unit: 'day', n: 14 },
        { unit: 'month', n: 1 }, { unit: 'month', n: 3 }, { unit: 'month', n: 6 },
        { unit: 'year', n: 1 },
    ];
    var UNIT_SECONDS = { minute: 60, hour: 3600, day: 86400, month: 2629800, year: 31557600 };

    function firstTickDate(tMin, step) {
        var d = new Date(tMin * 1000);
        d.setSeconds(0, 0);
        switch (step.unit) {
            case 'minute':
                d.setMinutes(Math.ceil(d.getMinutes() / step.n) * step.n);
                break;
            case 'hour':
                d.setMinutes(0);
                d.setHours(Math.ceil(d.getHours() / step.n) * step.n);
                break;
            case 'day':
                d.setHours(0, 0, 0, 0);
                if (d.getTime() < tMin * 1000) d.setDate(d.getDate() + 1);
                break;
            case 'month':
                d.setHours(0, 0, 0, 0);
                d.setDate(1);
                if (d.getTime() < tMin * 1000) d.setMonth(d.getMonth() + 1);
                break;
            case 'year':
                d.setHours(0, 0, 0, 0);
                d.setMonth(0, 1);
                if (d.getTime() < tMin * 1000) d.setFullYear(d.getFullYear() + 1);
                break;
            default:
                throw new Error('unknown time unit: ' + step.unit);
        }
        while (d.getTime() < tMin * 1000) advanceTick(d, step);
        return d;
    }

    function advanceTick(d, step) {
        switch (step.unit) {
            case 'minute': d.setMinutes(d.getMinutes() + step.n); break;
            case 'hour': d.setHours(d.getHours() + step.n); break;
            case 'day': d.setDate(d.getDate() + step.n); break;
            case 'month': d.setMonth(d.getMonth() + step.n); break;
            case 'year': d.setFullYear(d.getFullYear() + step.n); break;
            default: throw new Error('unknown time unit: ' + step.unit);
        }
    }

    // The finest step that keeps the tick count within the density cap, then
    // finer while the window would land fewer than two ticks.
    function timeTicks(tMin, tMax, plotWidth) {
        var targetTicks = Math.max(2, Math.floor(plotWidth / X_TICK_TARGET_PX));
        var minStep = (tMax - tMin) / targetTicks / X_TICK_DENSITY_CAP;
        var i = 0;
        while (i < TIME_STEPS.length - 1 && UNIT_SECONDS[TIME_STEPS[i].unit] * TIME_STEPS[i].n < minStep) i++;
        var ticks = ticksAt(TIME_STEPS[i], tMin, tMax);
        while (ticks.length < 2 && i > 0) ticks = ticksAt(TIME_STEPS[--i], tMin, tMax);
        return ticks;
    }

    function ticksAt(step, tMin, tMax) {
        var fmt;
        if (step.unit === 'minute' || step.unit === 'hour') {
            fmt = { hour: 'numeric', minute: '2-digit' };
        } else if (step.unit === 'day') {
            fmt = { month: 'short', day: 'numeric' };
        } else if (step.unit === 'month') {
            fmt = { month: 'short', year: 'numeric' };
        } else {
            fmt = { year: 'numeric' };
        }
        var ticks = [];
        var intraday = step.unit === 'minute' || step.unit === 'hour';
        for (var d = firstTickDate(tMin, step); d.getTime() <= tMax * 1000 && ticks.length < 50; advanceTick(d, step)) {
            var label;
            if (intraday && d.getHours() === 0 && d.getMinutes() === 0) {
                // Midnight anchors a multi-day intraday axis with the date.
                label = d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
            } else if (intraday) {
                label = d.toLocaleTimeString(undefined, fmt);
            } else {
                label = d.toLocaleDateString(undefined, fmt);
            }
            ticks.push({ t: d.getTime() / 1000, label: label });
        }
        return ticks;
    }

    function tooltipTimeFormat(tMin, tMax) {
        var opts = { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' };
        if (tMax - tMin > 300 * 86400) opts.year = 'numeric';
        return opts;
    }

    // X labels stay whole, apart and evenly spaced: a centred end label past 0
    // or `right` anchors to it (and drops if that crowds its neighbour), then
    // every k-th label shows, the smallest k that keeps them apart. Widths are
    // read once, before any write, so this costs one layout.
    function fitXLabels(texts, right) {
        var labels = texts.map(function(t) {
            var w = t.getComputedTextLength();
            return { el: t, left: Number(t.getAttribute('x')) - w / 2, w: w };
        });
        if (!labels.length) return;
        var first = labels[0], last = labels[labels.length - 1];
        if (first.left < 0) { first.left = 0; first.anchor = 'start'; }
        if (last.left + last.w > right) { last.left = right - last.w; last.anchor = 'end'; }
        function apart(a, b) { return a.left + a.w + X_LABEL_GAP <= b.left; }
        var shown = labels.slice();
        if (first.anchor && shown.length > 1 && !apart(first, shown[1])) shown.shift();
        if (last.anchor && shown.length > 1 && !apart(shown[shown.length - 2], last)) shown.pop();
        var kept;
        for (var k = 1; ; k++) {
            kept = shown.filter(function(_, j) { return j % k === 0; });
            if (kept.every(function(label, j) { return !j || apart(kept[j - 1], label); })) break;
        }
        labels.forEach(function(label) {
            if (kept.indexOf(label) < 0) {
                label.el.remove();
            } else if (label.anchor) {
                label.el.setAttribute('text-anchor', label.anchor);
                label.el.setAttribute('x', label.anchor === 'start' ? 0 : right);
            }
        });
    }

    // ── Series helpers ───────────────────────────────────────────────────────

    function lowerBound(times, t) {
        var lo = 0, hi = times.length;
        while (lo < hi) {
            var mid = (lo + hi) >> 1;
            if (times[mid] < t) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    function nearestIndex(times, t) {
        var i = lowerBound(times, t);
        if (i === 0) return 0;
        if (i === times.length) return times.length - 1;
        return t - times[i - 1] <= times[i] - t ? i - 1 : i;
    }

    // Cadence-based tooltip tolerance: a series contributes a row only when the
    // crosshair time falls within its own sampling rhythm, so compare series
    // with disjoint windows don't report far-away values as current.
    function medianGap(times) {
        if (times.length < 2) return Infinity;
        var gaps = [];
        for (var i = 1; i < times.length; i++) gaps.push(times[i] - times[i - 1]);
        gaps.sort(function(a, b) { return a - b; });
        return gaps[Math.floor(gaps.length / 2)];
    }

    function seriesClass(base, s) {
        return s.variant ? base + ' ' + base + '--' + s.variant : base;
    }

    // ── Renderer ─────────────────────────────────────────────────────────────

    function render(container, spec) {
        container.innerHTML = '';
        // The tooltip is absolutely positioned against the container, so the
        // container must be a positioned element — own that here rather than
        // relying on caller CSS.
        if (getComputedStyle(container).position === 'static') {
            container.style.position = 'relative';
        }

        var seriesList = spec.series;
        seriesList.forEach(function(s) {
            s._times = s.points.map(function(p) { return p.t; });
            s._tol = medianGap(s._times) * 1.5;
        });

        var legendEl = null;
        if (spec.legend) {
            legendEl = document.createElement('div');
            legendEl.className = 'pchart-legend';
            seriesList.forEach(function(s) {
                var item = document.createElement('span');
                item.className = 'pchart-legend-item';
                item.appendChild(makeKey(s));
                var label = document.createElement('span');
                label.textContent = s.label || '';
                item.appendChild(label);
                legendEl.appendChild(item);
            });
            container.appendChild(legendEl);
        }

        var svg = svgEl('svg', { 'class': 'pchart', role: 'img', 'aria-label': 'P&L chart' });
        container.appendChild(svg);

        var tooltip = document.createElement('div');
        tooltip.className = 'pchart-tooltip';
        tooltip.hidden = true;
        container.appendChild(tooltip);

        var dom = extents(seriesList);
        var timeFmt = tooltipTimeFormat(dom.tMin, dom.tMax);
        var height = spec.height || (container.clientHeight - (legendEl ? legendEl.offsetHeight : 0)) || 300;
        var geo = null;        // set by layout(): scales, crosshair nodes, per-series dots
        var yLabelWidth = 0;   // measured from rendered text; layout() re-runs once when it grows

        function xScale(t) {
            return MARGIN_LEFT + (t - dom.tMin) / (dom.tMax - dom.tMin) * geo.plotW;
        }
        function yScale(v) {
            return MARGIN_TOP + (1 - (v - dom.vMin) / (dom.vMax - dom.vMin)) * geo.plotH;
        }

        function layout() {
            var width = container.clientWidth;
            if (width <= 0) return;
            svg.setAttribute('width', width);
            svg.setAttribute('height', height);
            svg.setAttribute('viewBox', '0 0 ' + width + ' ' + height);
            while (svg.firstChild) svg.removeChild(svg.firstChild);

            var yScaleTicks = valueTicks(dom.vMin, dom.vMax);
            var yTicks = yScaleTicks.values;
            // Whole-dollar steps label without cents; the tooltip keeps them.
            var yDigits = yScaleTicks.step >= 1 ? 0 : 2;
            // Right margin fits the widest y label: start from a monospace estimate,
            // then trust the post-render measurement (see end of layout()).
            var labelChars = yTicks.reduce(function(m, v) { return Math.max(m, fmtUsd(v, yDigits).length); }, 0);
            var marginRight = Math.max(Math.ceil(labelChars * 11 * 0.62), Math.ceil(yLabelWidth)) + Y_LABEL_PAD + 2;
            geo = {
                width: width,
                plotW: Math.max(10, width - MARGIN_LEFT - marginRight),
                plotH: Math.max(10, height - MARGIN_TOP - MARGIN_BOTTOM),
                dots: [],
            };
            var plotBottom = MARGIN_TOP + geo.plotH;
            var plotRight = MARGIN_LEFT + geo.plotW;
            var xTicks = timeTicks(dom.tMin, dom.tMax, geo.plotW);

            var grid = svgEl('g', { 'class': 'pchart-grid' });
            xTicks.forEach(function(tick) {
                var x = xScale(tick.t).toFixed(1);
                grid.appendChild(svgEl('line', { x1: x, y1: MARGIN_TOP, x2: x, y2: plotBottom }));
            });
            yTicks.forEach(function(v) {
                var y = yScale(v).toFixed(1);
                grid.appendChild(svgEl('line', {
                    x1: MARGIN_LEFT, y1: y, x2: plotRight, y2: y,
                    'class': v === 0 ? 'pchart-grid-zero' : '',
                }));
            });
            svg.appendChild(grid);

            seriesList.forEach(function(s) {
                var coords = s.points.map(function(p) {
                    return xScale(p.t).toFixed(1) + ',' + yScale(p.v).toFixed(1);
                });
                if (s.points.length === 1) {
                    // A path needs two points — mark the lone snapshot instead.
                    var xy = coords[0].split(',');
                    svg.appendChild(decorate(svgEl('circle', {
                        cx: xy[0], cy: xy[1], r: 4,
                        'class': seriesClass('pchart-fill', s),
                    }), s));
                    return;
                }
                if (s.kind === 'area') {
                    var gradId = 'pchart-grad-' + (++_gradientSeq);
                    var defs = svgEl('defs', {});
                    var grad = svgEl('linearGradient', { id: gradId, x1: 0, y1: 0, x2: 0, y2: 1 });
                    grad.appendChild(svgEl('stop', { offset: '0', 'class': 'pchart-stop-top' }));
                    grad.appendChild(svgEl('stop', { offset: '1', 'class': 'pchart-stop-bottom' }));
                    defs.appendChild(grad);
                    svg.appendChild(defs);
                    var first = coords[0].split(',')[0];
                    var last = coords[coords.length - 1].split(',')[0];
                    svg.appendChild(svgEl('path', {
                        d: 'M' + coords.join('L') + 'L' + last + ',' + plotBottom + 'L' + first + ',' + plotBottom + 'Z',
                        fill: 'url(#' + gradId + ')',
                    }));
                }
                svg.appendChild(decorate(svgEl('path', {
                    d: 'M' + coords.join('L'),
                    'class': seriesClass('pchart-line', s),
                }), s));
            });

            var xAxis = svgEl('g', { 'text-anchor': 'middle' });
            xTicks.forEach(function(tick) {
                var text = svgEl('text', { x: xScale(tick.t).toFixed(1), y: height - 5 });
                text.textContent = tick.label;
                xAxis.appendChild(text);
            });
            svg.appendChild(xAxis);
            // Within the plot: past it, a label can run under the lowest y label.
            fitXLabels(Array.prototype.slice.call(xAxis.childNodes), plotRight);

            var yAxis = svgEl('g', {});
            yTicks.forEach(function(v) {
                var text = svgEl('text', {
                    x: plotRight + Y_LABEL_PAD, y: yScale(v).toFixed(1), dy: '0.32em',
                });
                text.textContent = fmtUsd(v, yDigits);
                yAxis.appendChild(text);
            });
            svg.appendChild(yAxis);

            // Fonts can render wider than the estimate — measure and re-run once.
            // The second pass reserves the measured width, so it always fits.
            var measured = 0;
            yAxis.querySelectorAll('text').forEach(function(t) {
                measured = Math.max(measured, t.getComputedTextLength());
            });
            if (measured > marginRight - Y_LABEL_PAD - 2 + 0.5) {
                yLabelWidth = measured;
                layout();
                return;
            }

            var cross = svgEl('g', { 'class': 'pchart-crosshair' });
            cross.style.display = 'none';
            cross.appendChild(svgEl('line', { x1: 0, y1: MARGIN_TOP, x2: 0, y2: plotBottom }));
            seriesList.forEach(function(s) {
                var dot = decorate(svgEl('circle', {
                    r: 4, 'class': 'pchart-marker ' + seriesClass('pchart-fill', s),
                }), s);
                geo.dots.push(dot);
                cross.appendChild(dot);
            });
            svg.appendChild(cross);
            geo.cross = cross;
            geo.crossLine = cross.firstChild;
        }

        function decorate(el, s) {
            if (s.color) {
                if (el.tagName === 'path') el.setAttribute('stroke', s.color);
                else el.setAttribute('fill', s.color);
            }
            return el;
        }

        function makeKey(s) {
            var key = document.createElement('span');
            key.className = seriesClass('pchart-key', s);
            if (s.color) key.style.background = s.color;
            return key;
        }

        // ── Crosshair + tooltip (pointer events: one path for mouse and touch) ──

        function hideCrosshair() {
            if (geo && geo.cross) geo.cross.style.display = 'none';
            tooltip.hidden = true;
        }

        function onPointer(evt) {
            if (!geo || !geo.cross) return;
            var svgRect = svg.getBoundingClientRect();
            var px = evt.clientX - svgRect.left;
            var t = dom.tMin + (px - MARGIN_LEFT) / geo.plotW * (dom.tMax - dom.tMin);

            // Snap to the globally nearest sample, then let each series report
            // its own value there (or stay silent when it has no coverage).
            var snapT = null, snapDist = Infinity;
            var hits = [];
            seriesList.forEach(function(s) {
                var i = nearestIndex(s._times, t);
                var dist = Math.abs(s._times[i] - t);
                if (dist < snapDist) { snapDist = dist; snapT = s._times[i]; }
            });
            if (snapT === null) return;
            seriesList.forEach(function(s, si) {
                var i = nearestIndex(s._times, snapT);
                if (Math.abs(s._times[i] - snapT) <= s._tol) {
                    hits.push({ s: s, si: si, point: s.points[i] });
                } else {
                    geo.dots[si].style.display = 'none';
                }
            });
            if (!hits.length) { hideCrosshair(); return; }

            var snapX = xScale(snapT).toFixed(1);
            geo.cross.style.display = '';
            geo.crossLine.setAttribute('x1', snapX);
            geo.crossLine.setAttribute('x2', snapX);
            hits.forEach(function(hit) {
                var dot = geo.dots[hit.si];
                dot.style.display = '';
                dot.setAttribute('cx', xScale(hit.point.t).toFixed(1));
                dot.setAttribute('cy', yScale(hit.point.v).toFixed(1));
            });

            tooltip.textContent = '';
            var time = document.createElement('div');
            time.className = 'pchart-tooltip-time';
            time.textContent = new Date(snapT * 1000).toLocaleString(undefined, timeFmt);
            tooltip.appendChild(time);
            hits.forEach(function(hit) {
                var row = document.createElement('div');
                row.className = 'pchart-tooltip-row';
                row.appendChild(makeKey(hit.s));
                var val = document.createElement('span');
                val.className = 'pchart-tooltip-val';
                val.textContent = fmtUsd(hit.point.v);
                row.appendChild(val);
                if (hit.s.label) {
                    var label = document.createElement('span');
                    label.className = 'pchart-tooltip-label';
                    label.textContent = hit.s.label;
                    row.appendChild(label);
                }
                tooltip.appendChild(row);
            });
            tooltip.hidden = false;

            // Position beside the crosshair, flipped past the midpoint and clamped
            // to the container (callers may clip overflow).
            var contRect = container.getBoundingClientRect();
            var anchorX = svgRect.left - contRect.left + Number(snapX);
            var left = anchorX + 12;
            if (left + tooltip.offsetWidth > container.clientWidth - 4) {
                left = anchorX - tooltip.offsetWidth - 12;
            }
            var top = evt.clientY - contRect.top - tooltip.offsetHeight / 2;
            tooltip.style.left = Math.max(4, left) + 'px';
            tooltip.style.top = Math.max(4, Math.min(top, container.clientHeight - tooltip.offsetHeight - 4)) + 'px';
        }

        svg.addEventListener('pointermove', onPointer);
        svg.addEventListener('pointerdown', onPointer);
        svg.addEventListener('pointerleave', hideCrosshair);
        svg.addEventListener('pointercancel', hideCrosshair);
        // Touch leaves no pointerleave behind — a tap outside the chart dismisses.
        function onDocPointerDown(evt) {
            if (!container.contains(evt.target)) hideCrosshair();
        }
        document.addEventListener('pointerdown', onDocPointerDown);

        var pendingFrame = null;
        var observer = new ResizeObserver(function() {
            // geo === null means layout bailed at zero width — retry now that
            // the container has a size.
            if (geo && container.clientWidth === geo.width) return;
            if (pendingFrame) cancelAnimationFrame(pendingFrame);
            pendingFrame = requestAnimationFrame(function() {
                pendingFrame = null;
                hideCrosshair();
                layout();
            });
        });

        layout();
        observer.observe(container);

        return {
            destroy: function() {
                observer.disconnect();
                if (pendingFrame) cancelAnimationFrame(pendingFrame);
                document.removeEventListener('pointerdown', onDocPointerDown);
                container.innerHTML = '';
            },
        };
    }

    return { render: render };
})();
