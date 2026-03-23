/**
 * FedEx Horizon — Multi-Agent Orchestrator Command Center
 */

const API_BASE_URL = window.location.origin;
let mainChart = null;
let errorChart = null;
let dashboardState = { 
    horizon: 'short_term', 
    loading: false, 
    lastUpdate: null, 
    autoRefresh: true 
};

/**
 * Format volume to Millions seamlessly
 */
function formatVolume(val) {
    if (val === null || val === undefined) return null;
    return val / 1_000_000;
}

/**
 * Custom Floating HTML Tooltip for Chart.js
 * Disables the boring black box and uses a styled DOM element
 */
const customHTMLTooltip = (context) => {
    let tooltipEl = document.getElementById('chartjs-tooltip');

    const tooltipModel = context.tooltip;
    if (tooltipModel.opacity === 0) {
        tooltipEl.style.opacity = 0;
        return;
    }

    if (tooltipModel.body) {
        const titleLines = tooltipModel.title || [];
        const bodyLines = tooltipModel.body.map(b => b.lines);

        let innerHtml = '';
        titleLines.forEach(title => {
            innerHtml += `<div class="tt-header">${title}</div>`;
        });

        innerHtml += '<div class="tt-body">';
        bodyLines.forEach((body, i) => {
            const colors = tooltipModel.labelColors[i];
            const marker = `<span class="tt-marker" style="background:${colors.backgroundColor}; box-shadow: 0 0 8px ${colors.backgroundColor}"></span>`;
            
            // Extract label and parse volume value
            const split = body[0].split(':');
            const labelStr = split[0];
            const valStr = parseFloat(split[1].replace(/,/g, '')).toFixed(2);

            innerHtml += `
                <div class="tt-row">
                    <div>${marker} <span style="color:var(--text-secondary)">${labelStr}</span></div>
                    <div class="tt-val">${valStr}M</div>
                </div>`;
        });
        innerHtml += '</div>';
        tooltipEl.innerHTML = innerHtml;
    }

    const position = context.chart.canvas.getBoundingClientRect();
    tooltipEl.style.opacity = 1;
    tooltipEl.style.left = position.left + window.scrollX + tooltipModel.caretX + 'px';
    tooltipEl.style.top = position.top + window.scrollY + tooltipModel.caretY + 'px';
};

/**
 * Initialise Chart.js with Neon Glows and Precision Axes
 */
function initCharts() {
    const mainCtx = document.getElementById('mainChart').getContext('2d');
    const errCtx = document.getElementById('errorChart')?.getContext('2d');

    // Smooth Neon Gradients
    const purpleGrad = mainCtx.createLinearGradient(0, 0, 0, 400);
    purpleGrad.addColorStop(0, 'rgba(124, 58, 237, 0.4)'); /* Accent Purple */
    purpleGrad.addColorStop(1, 'rgba(124, 58, 237, 0.01)');

    const orangeGrad = mainCtx.createLinearGradient(0, 0, 0, 400);
    orangeGrad.addColorStop(0, 'rgba(249, 115, 22, 0.25)'); /* Accent Orange */
    orangeGrad.addColorStop(1, 'rgba(249, 115, 22, 0.01)');

    Chart.defaults.font.family = "'Inter', sans-serif";
    Chart.defaults.color = "#94A3B8";

    // Create Main Line Chart with DropShadow Glows
    mainChart = new Chart(mainCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Historical Actual',
                    data: [],
                    borderColor: '#7C3AED',
                    backgroundColor: purpleGrad,
                    fill: false,
                    tension: 0.4,
                    borderWidth: 4,
                    pointRadius: 0,
                    pointHoverRadius: 6,
                    pointHoverBackgroundColor: '#FFFFFF',
                    pointHoverBorderColor: '#7C3AED',
                    pointHoverBorderWidth: 2,
                    spanGaps: true
                },
                {
                    label: 'Forecast Trajectory',
                    data: [],
                    borderColor: '#F97316',
                    backgroundColor: orangeGrad,
                    fill: true,
                    tension: 0.4,
                    borderWidth: 4,
                    borderDash: [8, 4],
                    pointRadius: 0,
                    pointHoverRadius: 6,
                    pointHoverBackgroundColor: '#FFFFFF',
                    pointHoverBorderColor: '#F97316',
                    pointHoverBorderWidth: 2,
                    spanGaps: true
                }
            ]
        },
        plugins: [{
            id: 'neon-glow',
            beforeDatasetsDraw: (chart) => {
                const ctx = chart.ctx;
                chart.data.datasets.forEach((dataset, i) => {
                    const meta = chart.getDatasetMeta(i);
                    if (!meta.hidden) {
                        ctx.save();
                        ctx.shadowBlur = i === 1 ? 15 : 20;
                        ctx.shadowColor = i === 1 ? 'rgba(249, 115, 22, 0.6)' : 'rgba(124, 58, 237, 0.8)';
                        ctx.shadowOffsetX = 0;
                        ctx.shadowOffsetY = 4;
                        ctx.stroke();
                        ctx.restore();
                    }
                });
            }
        }],
        options: {
            layout: { padding: { top: 20 } },
            responsive: true,
            maintainAspectRatio: false,
            animation: {
                duration: 1200,
                easing: 'easeOutQuart'
            },
            interaction: { mode: 'index', intersect: false },
            plugins: {
                legend: { display: false },
                tooltip: {
                    enabled: false, // Disable default
                    external: customHTMLTooltip
                }
            },
            scales: {
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.04)', drawBorder: false },
                    border: { display: false },
                    ticks: { 
                        color: '#64748B', font: { size: 12, weight: 600 },
                        padding: 10,
                        callback: val => val.toFixed(0)
                    },
                    grace: '15%'
                },
                x: {
                    grid: { display: false },
                    border: { display: false },
                    ticks: { color: '#64748B', font: { size: 10 }, maxRotation: 0, autoSkip: true, maxTicksLimit: 8, padding: 10 }
                }
            }
        }
    });

    if (errCtx) {
        errorChart = new Chart(errCtx, {
            type: 'bar',
            data: { labels: ['-5%', '-2%', '0', '+2%', '+5%'], datasets: [{ data: [5, 15, 50, 20, 10], backgroundColor: '#475569', borderRadius: 4 }] },
            options: {
                responsive: true, maintainAspectRatio: false,
                plugins: { legend: { display: false }, tooltip: { enabled: false } },
                scales: { 
                    x: { grid: { display: false }, border: { display: false }, ticks: { font: {size: 9} } }, 
                    y: { display: false } 
                }
            }
        });
    }
}

/**
 * Fetch and Map Data
 */
async function refreshDashboard() {
    if (dashboardState.loading) return;
    
    dashboardState.loading = true;
    document.body.classList.add('refreshing');
    updateStatusUI('SYNCING', 'loading');
    
    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ horizon: dashboardState.horizon })
        });

        const result = await response.json();
        
        if (!response.ok) {
            handleError(result.detail || "API Sync Failure");
            return;
        }

        const data = result.data;
        if (!data || data.length === 0) return;

        // Apply Data to Arrays
        const labels = data.map(d => {
            const date = new Date(d.date);
            return `${date.getDate()} ${date.toLocaleString('en-US', {month: 'short'})}`;
        });
        const actuals = data.map(d => formatVolume(d.historical_volume));
        const predicts = data.map(d => formatVolume(d.forecast_volume));

        // Smoothly inject into Chart
        mainChart.data.labels = labels;
        mainChart.data.datasets[0].data = actuals;
        mainChart.data.datasets[1].data = predicts;
        mainChart.update();

        // Update KPIs
        updateKPIs(result.metrics, predicts[predicts.length-1]);
        addLog(`agent::consensus_reached[${dashboardState.horizon}]`, 'sys-var');
        
        setTimeout(() => updateStatusUI('HEALTHY', 'positive'), 800);

    } catch (err) {
        addLog(`err::network_dropped [${err.message}]`, 'sys-alert');
        updateStatusUI('DEGRADED', 'negative');
    } finally {
        dashboardState.loading = false;
        // Small delay to allow CSS shimmer to fade out smoothly
        setTimeout(() => document.body.classList.remove('refreshing'), 300);
    }
}

function updateKPIs(metrics, lastForecast) {
    if (!metrics) return;
    
    document.getElementById('kpi-volume').innerText = `${lastForecast.toFixed(1)}M`;
    document.getElementById('kpi-accuracy').innerText = `${(100 - metrics.mape).toFixed(1)}%`;
    document.getElementById('kpi-mae').innerText = `${(metrics.mae / 1000).toFixed(0)}K`;
}

function updateStatusUI(text, stateClass) {
    const kpiStatus = document.getElementById('kpi-status');
    const bar = document.getElementById('kpi-status-bar');
    
    kpiStatus.innerText = text;
    kpiStatus.className = `kpi-value status-text ${stateClass === 'positive' ? 'status-optimal' : ''}`;
    
    // Manage status bar colors
    bar.className = `status-bar ${stateClass}`;
    if (stateClass === 'positive') {
        bar.style.backgroundColor = 'var(--positive)';
        bar.style.width = '100%';
    } else if (stateClass === 'negative') {
        bar.style.backgroundColor = 'var(--negative)';
        bar.style.width = '40%';
    }
}

function handleError(msg) {
    addLog(`err::${msg.toLowerCase().replace(/ /g, '_')}`, 'sys-alert');
}

function addLog(msg, typeClass = '') {
    const container = document.getElementById('log-container');
    if (!container) return;
    
    const time = new Date().toLocaleTimeString('en-US', { hour12: false, hour: '2-digit', minute:'2-digit', second:'2-digit' });
    const item = document.createElement('div');
    item.className = `log-entry ${typeClass}`;
    item.innerText = `[${time}] ${msg}`;
    
    container.appendChild(item); // Append to bottom since terminal flex direction is column
    if (container.children.length > 25) container.removeChild(container.firstChild);
    container.scrollTop = container.scrollHeight;
}

/**
 * Boot Sequence
 */
document.querySelectorAll('.toggle-btn').forEach(btn => {
    btn.addEventListener('click', (e) => {
        const horizon = e.target.getAttribute('data-horizon');
        if (horizon === dashboardState.horizon || dashboardState.loading) return;

        document.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
        e.target.classList.add('active');
        
        dashboardState.horizon = horizon;
        refreshDashboard();
    });
});

window.addEventListener('DOMContentLoaded', () => {
    initCharts();
    addLog('agent::swarm_initialized', 'sys-var');
    refreshDashboard();

    setInterval(() => {
        if (dashboardState.autoRefresh && !dashboardState.loading) {
            refreshDashboard();
        }
    }, 60000); // 60s telemetry loop
});
