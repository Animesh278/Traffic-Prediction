/**
 * VANET Traffic Charts Module
 * Chart.js configurations and rendering helpers
 */

const Charts = (() => {
    const COLORS = {
        freeflow: '#10b981',
        moderate: '#f59e0b',
        heavy: '#f97316',
        gridlock: '#ef4444',
        primary: '#6366f1',
        primaryLight: '#818cf8',
        text: '#94a3b8',
        grid: '#334155',
        bg: '#1e293b'
    };

    const CLASS_COLORS = [COLORS.freeflow, COLORS.moderate, COLORS.heavy, COLORS.gridlock];
    const CLASS_NAMES = ['Free-flow', 'Moderate', 'Heavy', 'Gridlock'];

    // Common chart defaults
    const baseOptions = {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
            legend: {
                labels: { color: COLORS.text, font: { family: 'Inter', size: 12 }, padding: 16 }
            },
            tooltip: {
                backgroundColor: 'rgba(15,23,42,0.95)',
                titleColor: '#f1f5f9',
                bodyColor: '#94a3b8',
                borderColor: '#334155',
                borderWidth: 1,
                cornerRadius: 8,
                padding: 12,
                titleFont: { weight: 'bold' }
            }
        },
        scales: {
            x: { ticks: { color: COLORS.text }, grid: { color: COLORS.grid, lineWidth: 0.5 } },
            y: { ticks: { color: COLORS.text }, grid: { color: COLORS.grid, lineWidth: 0.5 } }
        }
    };

    function createDoughnut(canvasId, labels, data, colors) {
        const ctx = document.getElementById(canvasId);
        if (!ctx) return null;
        return new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels,
                datasets: [{
                    data,
                    backgroundColor: colors || CLASS_COLORS,
                    borderColor: '#0f172a',
                    borderWidth: 3,
                    hoverOffset: 8
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '65%',
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { color: COLORS.text, font: { size: 12 }, padding: 16, usePointStyle: true }
                    },
                    tooltip: baseOptions.plugins.tooltip
                }
            }
        });
    }

    function createBar(canvasId, labels, data, options = {}) {
        const ctx = document.getElementById(canvasId);
        if (!ctx) return null;
        const colors = options.colors || labels.map((_, i) => {
            const hue = 240 + (i * 15);
            return `hsla(${hue}, 70%, 65%, 0.85)`;
        });
        return new Chart(ctx, {
            type: 'bar',
            data: {
                labels,
                datasets: [{
                    label: options.label || 'Value',
                    data,
                    backgroundColor: colors,
                    borderColor: colors.map(c => c.replace('0.85', '1')),
                    borderWidth: 1,
                    borderRadius: 6,
                    barPercentage: 0.7
                }]
            },
            options: {
                ...baseOptions,
                indexAxis: options.horizontal ? 'y' : 'x',
                plugins: {
                    ...baseOptions.plugins,
                    legend: { display: false }
                }
            }
        });
    }

    function createLine(canvasId, labels, datasets, options = {}) {
        const ctx = document.getElementById(canvasId);
        if (!ctx) return null;
        return new Chart(ctx, {
            type: 'line',
            data: { labels, datasets },
            options: {
                ...baseOptions,
                interaction: { mode: 'index', intersect: false },
                plugins: {
                    ...baseOptions.plugins,
                    legend: { ...baseOptions.plugins.legend, position: 'top' }
                },
                elements: {
                    point: { radius: 3, hoverRadius: 6 },
                    line: { tension: 0.3 }
                }
            }
        });
    }

    function createRadar(canvasId, labels, datasets) {
        const ctx = document.getElementById(canvasId);
        if (!ctx) return null;
        return new Chart(ctx, {
            type: 'radar',
            data: { labels, datasets },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: { color: COLORS.text, font: { size: 11 }, usePointStyle: true, padding: 12 }
                    },
                    tooltip: baseOptions.plugins.tooltip
                },
                scales: {
                    r: {
                        angleLines: { color: COLORS.grid },
                        grid: { color: COLORS.grid },
                        pointLabels: { color: COLORS.text, font: { size: 10 } },
                        ticks: { display: false }
                    }
                }
            }
        });
    }

    function createHorizontalBar(canvasId, labels, data, colors) {
        const ctx = document.getElementById(canvasId);
        if (!ctx) return null;
        return new Chart(ctx, {
            type: 'bar',
            data: {
                labels,
                datasets: [{
                    data,
                    backgroundColor: colors || data.map(v => v >= 0 ? 'rgba(99,102,241,0.7)' : 'rgba(239,68,68,0.7)'),
                    borderRadius: 4,
                    barPercentage: 0.65
                }]
            },
            options: {
                ...baseOptions,
                indexAxis: 'y',
                plugins: { ...baseOptions.plugins, legend: { display: false } },
                scales: {
                    x: { ...baseOptions.scales.x, grid: { ...baseOptions.scales.x.grid } },
                    y: { ...baseOptions.scales.y, grid: { display: false } }
                }
            }
        });
    }

    // Gauge chart using doughnut
    function createGauge(canvasId, value, maxValue = 100) {
        const ctx = document.getElementById(canvasId);
        if (!ctx) return null;
        const percentage = Math.min(value / maxValue, 1);
        let color = COLORS.freeflow;
        if (value > 75) color = COLORS.gridlock;
        else if (value > 50) color = COLORS.heavy;
        else if (value > 25) color = COLORS.moderate;

        return new Chart(ctx, {
            type: 'doughnut',
            data: {
                datasets: [{
                    data: [value, maxValue - value],
                    backgroundColor: [color, '#1e293b'],
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                rotation: -90,
                circumference: 180,
                cutout: '75%',
                plugins: { legend: { display: false }, tooltip: { enabled: false } }
            }
        });
    }

    return { createDoughnut, createBar, createLine, createRadar, createHorizontalBar, createGauge, COLORS, CLASS_COLORS, CLASS_NAMES };
})();
