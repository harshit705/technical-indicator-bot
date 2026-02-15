/**
 * Professional Dashboard JavaScript
 * Handles real-time updates, charts, and interactions
 */

class ProfessionalDashboard {
    constructor() {
        this.charts = {};
        this.refreshInterval = 5000;  // 5 seconds
        this.init();
    }

    init() {
        console.log('Initializing Professional Dashboard');
        this.setupEventListeners();
        this.setupCharts();
        this.loadData();
        setInterval(() => this.loadData(), this.refreshInterval);
    }

    setupEventListeners() {
        // Theme toggle
        document.getElementById('themeToggle')?.addEventListener('click', () => {
            document.documentElement.classList.toggle('dark-mode');
            localStorage.setItem('theme', document.documentElement.classList.contains('dark-mode') ? 'dark' : 'light');
        });

        // Export journal
        document.getElementById('exportJournal')?.addEventListener('click', () => {
            this.exportTradeJournal();
        });

        // Restore saved theme
        if (localStorage.getItem('theme') === 'dark') {
            document.documentElement.classList.add('dark-mode');
        }
    }

    setupCharts() {
        // Price Chart
        const priceCtx = document.getElementById('priceChart')?.getContext('2d');
        if (priceCtx) {
            this.charts.price = new Chart(priceCtx, {
                type: 'line',
                data: {
                    labels: [],
                    datasets: [
                        {
                            label: 'Price',
                            data: [],
                            borderColor: '#667eea',
                            backgroundColor: 'rgba(102, 126, 234, 0.1)',
                            borderWidth: 2,
                            tension: 0.4,
                            fill: true,
                        },
                        {
                            label: 'EMA 20',
                            data: [],
                            borderColor: '#48bb78',
                            borderWidth: 1,
                            borderDash: [5, 5],
                            fill: false,
                        },
                        {
                            label: 'EMA 50',
                            data: [],
                            borderColor: '#f56565',
                            borderWidth: 1,
                            borderDash: [5, 5],
                            fill: false,
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: true,
                    plugins: {
                        legend: {
                            position: 'top',
                        }
                    },
                    scales: {
                        y: {
                            beginAtZero: false,
                        }
                    }
                }
            });
        }

        // Confidence Gauge
        const gaugeCtx = document.getElementById('confidenceGauge')?.getContext('2d');
        if (gaugeCtx) {
            this.charts.gauge = new Chart(gaugeCtx, {
                type: 'doughnut',
                data: {
                    datasets: [{
                        data: [50, 50],
                        backgroundColor: ['#667eea', 'rgba(0,0,0,0.1)'],
                        borderWidth: 0,
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: true,
                    circumference: 180,
                    rotation: 270,
                    plugins: {
                        legend: {
                            display: false
                        }
                    }
                }
            });
        }
    }

    async loadData() {
        try {
            const response = await axios.get('/api/dashboard');
            const data = response.data;

            this.updateMetrics(data);
            this.updateCharts(data);
            this.updateSignal(data);
            this.updateRiskMetrics(data);
            this.updateTrades(data);
            this.updateSystemStatus(data.system_status);
        } catch (error) {
            console.error('Error loading dashboard data:', error);
            this.showNotification('Error loading data', 'error');
        }
    }

    updateMetrics(data) {
        // Price
        const price = data.price || 0;
        const change = data.price_change || 0;
        document.getElementById('currentPrice').textContent = `₹${price.toFixed(2)}`;
        
        const changeEl = document.getElementById('priceChange');
        changeEl.textContent = `${change > 0 ? '+' : ''}${change.toFixed(2)}%`;
        changeEl.className = `metric-change ${change >= 0 ? '' : 'negative'}`;

        // Signal Strength
        document.getElementById('signalStrength').textContent = `${data.confidence || 0}%`;
        document.getElementById('signalType').textContent = data.signal || 'HOLD';

        // Backtest metrics
        document.getElementById('winRate').textContent = `${data.win_rate || 0}%`;
        document.getElementById('sharpeRatio').textContent = `${data.sharpe_ratio || 0}`.substring(0, 5);
    }

    updateCharts(data) {
        // Update price chart
        if (this.charts.price && data.historical_data) {
            const chart = this.charts.price;
            chart.data.labels = data.historical_data.dates || [];
            chart.data.datasets[0].data = data.historical_data.prices || [];
            chart.data.datasets[1].data = data.historical_data.ema20 || [];
            chart.data.datasets[2].data = data.historical_data.ema50 || [];
            chart.update();
        }

        // Update gauge
        if (this.charts.gauge) {
            const confidence = data.confidence || 50;
            this.charts.gauge.data.datasets[0].data = [confidence, 100 - confidence];
            this.charts.gauge.update();
            document.getElementById('gaugeLabel').textContent = `${confidence}%`;
        }
    }

    updateSignal(data) {
        const signal = data.signal || 'HOLD';
        const signalEl = document.querySelector('.signal-badge');
        
        signalEl.className = `signal-badge ${signal.toLowerCase()}`;
        signalEl.textContent = signal;

        // Update reasons
        const reasons = data.reasons || ['No data available'];
        const reasonsList = document.getElementById('signalReasons');
        reasonsList.innerHTML = reasons.map(r => `<li>${r}</li>`).join('');

        // Update component scores
        if (data.component_scores) {
            this.updateConfidenceBreakdown(data.component_scores);
        }
    }

    updateConfidenceBreakdown(scores) {
        const components = [
            { id: 'ema', key: 'ema_trend', label: 'EMA' },
            { id: 'macd', key: 'macd_momentum', label: 'MACD' },
            { id: 'rsi', key: 'rsi_reversal', label: 'RSI' },
            { id: 'volume', key: 'volume_confirmation', label: 'Volume' },
        ];

        components.forEach(comp => {
            const score = scores[comp.key] || 50;
            const bar = document.getElementById(`bar-${comp.id}`);
            if (bar) {
                bar.style.setProperty('--width', `${score}%`);
            }
        });
    }

    updateRiskMetrics(data) {
        document.getElementById('maxDrawdown').textContent = `${data.max_drawdown || 0}%`;
        document.getElementById('currentDrawdown').textContent = `${data.current_drawdown || 0}%`;
        document.getElementById('sortinoRatio').textContent = `${data.sortino_ratio || 0}`.substring(0, 5);
        document.getElementById('cagr').textContent = `${data.cagr || 0}%`;
        document.getElementById('riskRewardRatio').textContent = (data.risk_reward_ratio || 0).toFixed(2);
    }

    updateTrades(data) {
        const trades = data.recent_trades || [];
        const tbody = document.getElementById('tradesBody');

        if (trades.length === 0) {
            tbody.innerHTML = '<tr><td colspan="6" class="text-center">No trades yet</td></tr>';
            return;
        }

        tbody.innerHTML = trades.map(trade => `
            <tr>
                <td>${new Date(trade.date).toLocaleDateString()}</td>
                <td><span class="badge badge-${trade.type.toLowerCase()}">${trade.type}</span></td>
                <td>₹${trade.price?.toFixed(2) || 0}</td>
                <td>${trade.qty || 0}</td>
                <td class="${trade.pnl >= 0 ? 'text-success' : 'text-danger'}">
                    ₹${trade.pnl?.toFixed(2) || 0}
                </td>
                <td class="${trade.pnl_pct >= 0 ? 'text-success' : 'text-danger'}">
                    ${trade.pnl_pct >= 0 ? '+' : ''}${trade.pnl_pct?.toFixed(2) || 0}%
                </td>
            </tr>
        `).join('');
    }

    updateSystemStatus(status) {
        if (!status) return;

        const statusDot = document.getElementById('statusDot');
        const statusText = document.getElementById('statusText');

        const isHealthy = status.cpu_percent < 80 && status.memory_percent < 85;
        
        statusDot.style.background = isHealthy ? '#48bb78' : '#f56565';
        statusText.textContent = isHealthy ? 'Healthy' : 'Issues';
    }

    exportTradeJournal() {
        const trades = this.getTrades();
        const csv = this.generateCSV(trades);
        const blob = new Blob([csv], { type: 'text/csv' });
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `trade-journal-${new Date().toISOString().split('T')[0]}.csv`;
        a.click();
        window.URL.revokeObjectURL(url);
        this.showNotification('Trade journal exported!', 'success');
    }

    getTrades() {
        const rows = document.querySelectorAll('.trades-table tbody tr');
        return Array.from(rows).map(row => ({
            date: row.cells[0].textContent,
            type: row.cells[1].textContent,
            price: row.cells[2].textContent,
            qty: row.cells[3].textContent,
            pnl: row.cells[4].textContent,
            pnl_pct: row.cells[5].textContent,
        }));
    }

    generateCSV(trades) {
        const headers = ['Date', 'Type', 'Price', 'Quantity', 'P&L', 'P&L %'];
        const rows = trades.map(t => [t.date, t.type, t.price, t.qty, t.pnl, t.pnl_pct]);
        return [headers, ...rows].map(row => row.join(',')).join('\n');
    }

    showNotification(message, type = 'info') {
        const container = document.getElementById('notificationContainer');
        const notification = document.createElement('div');
        notification.className = `notification ${type}`;
        
        const iconMap = {
            success: 'check-circle',
            error: 'exclamation-circle',
            warning: 'warning',
            info: 'info-circle',
        };

        notification.innerHTML = `
            <i class="fas fa-${iconMap[type]}"></i>
            <span>${message}</span>
        `;

        container.appendChild(notification);

        setTimeout(() => {
            notification.remove();
        }, 4000);
    }
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', () => {
    window.dashboard = new ProfessionalDashboard();
});
