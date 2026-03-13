/**
 * Technical Indicator Bot - Dashboard JavaScript
 * Handles real-time data updates, charts, and UI interactions
 */

// Global state
let currentStock = null;
let currentData = null;
let priceChart = null;
let autoRefreshInterval = null;

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    initializeEventListeners();
    checkHealthStatus();
    loadModelInfo();
    
    // Load default stock
    const defaultStock = document.getElementById('stockSelect').value;
    loadStockData(defaultStock);
});

// ============================================
// Event Listeners
// ============================================

function initializeEventListeners() {
    const loadBtn = document.getElementById('loadBtn');
    const refreshBtn = document.getElementById('refreshBtn');
    const stockSelect = document.getElementById('stockSelect');

    loadBtn.addEventListener('click', function() {
        const stock = stockSelect.value;
        loadStockData(stock);
    });

    refreshBtn.addEventListener('click', function() {
        if (autoRefreshInterval) {
            clearInterval(autoRefreshInterval);
            autoRefreshInterval = null;
            refreshBtn.textContent = 'Auto Refresh';
            refreshBtn.classList.remove('active');
        } else {
            refreshBtn.textContent = '⏹ Stop Refresh';
            refreshBtn.classList.add('active');
            
            // Load data immediately
            loadStockData(stockSelect.value);
            
            // Set refresh interval (every 30 seconds)
            autoRefreshInterval = setInterval(function() {
                loadStockData(stockSelect.value);
            }, 30000);
        }
    });

    stockSelect.addEventListener('change', function() {
        if (autoRefreshInterval) {
            clearInterval(autoRefreshInterval);
            autoRefreshInterval = null;
            refreshBtn.textContent = 'Auto Refresh';
            refreshBtn.classList.remove('active');
        }
    });
}

// ============================================
// Data Loading
// ============================================

function loadStockData(symbol) {
    const loading = document.getElementById('loadingIndicator');
    const error = document.getElementById('errorMessage');
    
    loading.style.display = 'flex';
    error.style.display = 'none';

    fetch(`/api/stock/${symbol}`)
        .then(response => {
            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }
            return response.json();
        })
        .then(data => {
            currentStock = symbol;
            // Normalize backend response so UI code can safely access expected fields
            const normalized = normalizeApiResponse(data);
            currentData = normalized;

            loading.style.display = 'none';
            updateUI(normalized);
            updateCharts(normalized);
        })
        .catch(error => {
            console.error('Error loading data:', error);
            loading.style.display = 'none';
            showError(`Failed to load data for ${symbol}: ${error.message}`);
        });
}

function checkHealthStatus() {
    fetch('/api/health')
        .then(response => response.json())
        .then(data => {
            const indicator = document.getElementById('statusIndicator');
            const text = document.getElementById('statusText');
            
            if (data.status === 'healthy') {
                indicator.classList.add('healthy');
                text.textContent = 'System Healthy';
            } else {
                text.textContent = 'System Unhealthy';
            }
        })
        .catch(error => {
            console.error('Health check failed:', error);
            document.getElementById('statusText').textContent = 'Connection Error';
        });
}

function loadModelInfo() {
    fetch('/api/model/info')
        .then(response => response.json())
        .then(data => {
            updateModelInfo(data);
        })
        .catch(error => {
            console.error('Error loading model info:', error);
        });
}

// ============================================
// UI Updates
// ============================================

// Normalize API responses to support multiple backend shapes
function normalizeApiResponse(data) {
    if (!data) return {};

    // Support responses that use either `latest_indicators` (old) or `indicators`/`chart` (backend)
    const srcIndicators = data.latest_indicators || data.indicators || {};
    const chart = data.chart || data.chart_data || {};

    const close = srcIndicators.close ?? data.latest_price ?? (chart.close && chart.close.length ? chart.close[chart.close.length - 1] : null) ?? null;
    const volume = srcIndicators.volume ?? data.latest_volume ?? (chart.volume && chart.volume.length ? chart.volume[chart.volume.length - 1] : null) ?? null;

    // Professional/Rule based signal mapping
    const pro = data.professional_signal || (data.signal_details && data.signal_details.rule_based) || null;

    // AI signal mapping
    const ai = data.ai_signal || (data.signal_details && data.signal_details.ai) || null;

    // Final signal mapping: backend may return top-level `signal` object or `final_signal`
    let finalSignal = data.final_signal || null;
    if (!finalSignal && data.signal) {
        if (typeof data.signal === 'object') {
            finalSignal = { signal: data.signal.type || data.signal.signal || data.signal, confidence: data.signal.confidence ?? 0 };
        } else {
            finalSignal = { signal: data.signal, confidence: 0 };
        }
    }

    return {
        symbol: data.symbol || data.ticker || null,
        timestamp: data.timestamp || data.timestamp_iso || new Date().toISOString(),
        latest_indicators: {
            close: close,
            volume: volume,
            rsi: srcIndicators.rsi ?? null,
            ema_20: srcIndicators.ema_20 ?? srcIndicators.ema20 ?? null,
            ema_50: srcIndicators.ema_50 ?? srcIndicators.ema50 ?? null,
            macd: srcIndicators.macd ?? null,
            macd_signal: srcIndicators.macd_signal ?? null,
        },
        professional_signal: pro,
        risk_management: data.risk_management || null,
        position_sizing: data.position_sizing || null,
        ai_signal: ai,
        final_signal: finalSignal,
        chart_data: {
            dates: chart.dates || [],
            close: chart.close || [],
            ema_20: chart.ema_20 || chart.ema20 || [],
            ema_50: chart.ema_50 || chart.ema50 || [],
            rsi: chart.rsi || [],
            macd: chart.macd || [],
            volume: chart.volume || [],
            markers: chart.markers || []
        }
    };
}

function updateUI(data) {
    // Show sections
    document.getElementById('stockInfoSection').style.display = 'block';
    document.getElementById('indicatorsSection').style.display = 'block';
    document.getElementById('signalsSection').style.display = 'block';
    document.getElementById('chartSection').style.display = 'block';

    // Update stock info
    document.getElementById('stockSymbol').textContent = data.symbol || 'N/A';
    document.getElementById('lastUpdated').textContent = data.timestamp ? new Date(data.timestamp).toLocaleTimeString() : '--:--:--';
    const priceVal = data.latest_indicators && data.latest_indicators.close;
    document.getElementById('currentPrice').textContent = (priceVal !== null && priceVal !== undefined) ? `₹ ${Number(priceVal).toFixed(2)}` : '---';
    const volVal = data.latest_indicators && data.latest_indicators.volume;
    document.getElementById('currentVolume').textContent = (volVal !== null && volVal !== undefined) ? formatNumber(volVal) : '---';

    // FIX BUG 3: Add stale data warning badge (⚠️) near price if data is stale
    if (data.data_freshness && !data.data_freshness.is_fresh) {
        const warningHTML = `<span style="color: #ef4444; font-weight: bold; margin-left: 10px;">⚠️ Stale Data (${data.data_freshness.age_hours}h old)</span>`;
        const priceEl = document.getElementById('currentPrice');
        if (priceEl.querySelector('.stale-warning')) {
            priceEl.querySelector('.stale-warning').remove();
        }
        const warningEl = document.createElement('span');
        warningEl.className = 'stale-warning';
        warningEl.innerHTML = warningHTML;
        priceEl.parentElement.appendChild(warningEl);
    }

    // Update indicators
    updateIndicators(data.latest_indicators);

    // Update signals
    updateSignals(data);

    // Show professional analytics
    if (data.professional_signal) {
        let pro = data.professional_signal;
        let proDiv = document.getElementById('proSignalCard');
        if (!proDiv) {
            proDiv = document.createElement('div');
            proDiv.className = 'signal-card';
            proDiv.id = 'proSignalCard';
            document.getElementById('signalsSection').appendChild(proDiv);
        }
        proDiv.innerHTML = `
            <div class="signal-header">
                <h3>Professional Signal</h3>
                <div class="signal-badge" style="font-size:1.2em;">${pro.signal}</div>
            </div>
            <div class="signal-body">
                <div>Buy Score: <b>${pro.buy_score.toFixed(2)}%</b></div>
                <div>Sell Score: <b>${pro.sell_score.toFixed(2)}%</b></div>
                <div>Confidence: <b>${pro.confidence.toFixed(2)}%</b></div>
                <div style="font-size:0.95em;">${pro.details && pro.details.reason ? pro.details.reason : ''}</div>
            </div>
        `;
    }
    if (data.risk_management) {
        let risk = data.risk_management;
        let riskDiv = document.getElementById('riskCard');
        if (!riskDiv) {
            riskDiv = document.createElement('div');
            riskDiv.className = 'signal-card';
            riskDiv.id = 'riskCard';
            document.getElementById('signalsSection').appendChild(riskDiv);
        }
        riskDiv.innerHTML = `
            <div class="signal-header"><h3>Risk Management</h3></div>
            <div class="signal-body">
                <div>Entry: <b>₹${risk.entry_price ? risk.entry_price.toFixed(2) : '--'}</b></div>
                <div>Stop Loss: <b>₹${risk.stop_loss ? risk.stop_loss.toFixed(2) : '--'}</b></div>
                <div>Take Profit: <b>₹${risk.take_profit ? risk.take_profit.toFixed(2) : '--'}</b></div>
                <div>Risk:Reward: <b>${risk.risk_reward_ratio ? risk.risk_reward_ratio.toFixed(2) : '--'}</b></div>
            </div>
        `;
    }
    if (data.position_sizing) {
        let pos = data.position_sizing;
        let posDiv = document.getElementById('posCard');
        if (!posDiv) {
            posDiv = document.createElement('div');
            posDiv.className = 'signal-card';
            posDiv.id = 'posCard';
            document.getElementById('signalsSection').appendChild(posDiv);
        }
        posDiv.innerHTML = `
            <div class="signal-header"><h3>Position Sizing</h3></div>
            <div class="signal-body">
                <div>Quantity: <b>${pos.quantity ?? '--'}</b></div>
                <div>Position Value: <b>₹${pos.position_value ? pos.position_value.toFixed(2) : '--'}</b></div>
                <div>Position %: <b>${pos.position_percent ? pos.position_percent.toFixed(2) : '--'}%</b></div>
            </div>
        `;
    }
}

function updateIndicators(indicators) {
    // RSI
    if (indicators.rsi !== null) {
        const rsi = indicators.rsi;
        document.getElementById('rsiValue').textContent = rsi.toFixed(2);
        
        const rsiFill = document.getElementById('rsiFill');
        rsiFill.style.width = (rsi / 100) * 100 + '%';
        
        // Color based on RSI value
        if (rsi > 70) {
            rsiFill.style.background = 'linear-gradient(90deg, #ef4444, #dc2626)';
        } else if (rsi < 30) {
            rsiFill.style.background = 'linear-gradient(90deg, #10b981, #059669)';
        } else {
            rsiFill.style.background = 'linear-gradient(90deg, #6366f1, #8b5cf6)';
        }
    }

    // EMA
    if (indicators.ema_20 !== null && indicators.ema_50 !== null) {
        document.getElementById('ema20Value').textContent = indicators.ema_20.toFixed(2);
        document.getElementById('ema50Value').textContent = indicators.ema_50.toFixed(2);
        
        const emaStatus = document.getElementById('emaStatus');
        if (indicators.ema_20 > indicators.ema_50) {
            emaStatus.textContent = '📈 Bullish (EMA20 > EMA50)';
            emaStatus.className = 'indicator-status bullish';
        } else {
            emaStatus.textContent = '📉 Bearish (EMA20 < EMA50)';
            emaStatus.className = 'indicator-status bearish';
        }
    }

    // MACD
    if (indicators.macd !== null && indicators.macd_signal !== null) {
        document.getElementById('macdValue').textContent = indicators.macd.toFixed(4);
        document.getElementById('macdSignalValue').textContent = indicators.macd_signal.toFixed(4);
        
        const macdStatus = document.getElementById('macdStatus');
        if (indicators.macd > indicators.macd_signal) {
            macdStatus.textContent = '📈 Bullish (MACD > Signal)';
            macdStatus.className = 'indicator-status bullish';
        } else {
            macdStatus.textContent = '📉 Bearish (MACD < Signal)';
            macdStatus.className = 'indicator-status bearish';
        }
    }
}

function updateSignals(data) {
    // Rule-based signal (safe access) - support both normalized and legacy shapes
    const ruleSignalObj = data.professional_signal || data.rule_based_signal || (data.signal_details && data.signal_details.rule_based) || {};
    const ruleSignal = ruleSignalObj.signal || 'N/A';
    updateSignalBadge('ruleSignalBadge', ruleSignal);
    document.getElementById('buyScore').textContent = ruleSignalObj.buy_score !== undefined ? ruleSignalObj.buy_score : '0';
    document.getElementById('sellScore').textContent = ruleSignalObj.sell_score !== undefined ? ruleSignalObj.sell_score : '0';
    // Display reasons
    const reasonsList = ruleSignalObj.reasons || [];
    const reasonsHtml = reasonsList.length > 0 
        ? `<ul>${reasonsList.map(r => `<li>${r}</li>`).join('')}</ul>`
        : '<p>No specific reasons available</p>';
    document.getElementById('signalReasons').innerHTML = reasonsHtml;

    // AI signal (safe access)
    const aiSignalObj = data.ai_signal || {};
    if (aiSignalObj && aiSignalObj.signal && aiSignalObj.signal !== 'N/A') {
        document.getElementById('aiSignalCard').style.display = 'block';
        updateSignalBadge('aiSignalBadge', aiSignalObj.signal);
        // AI confidence may be 0-1 or 0-100 depending on backend; normalize to percentage
        let aiConfRaw = Number(aiSignalObj.confidence) || 0;
        let aiConfidence = aiConfRaw > 1 ? aiConfRaw : (aiConfRaw * 100);
        aiConfidence = aiConfidence.toFixed(1);
        document.getElementById('aiConfidenceText').textContent = aiConfidence + '%';
        document.getElementById('aiConfidenceFill').style.width = aiConfidence + '%';
        // Update probabilities
        const probs = aiSignalObj.probabilities || {};
        const probsHtml = `
            <div class="probability-item">
                <div class="label">BUY</div>
                <div class="value">${(probs.BUY !== undefined ? (probs.BUY * 100).toFixed(1) : '0.0')}%</div>
            </div>
            <div class="probability-item">
                <div class="label">SELL</div>
                <div class="value">${(probs.SELL !== undefined ? (probs.SELL * 100).toFixed(1) : '0.0')}%</div>
            </div>
            <div class="probability-item">
                <div class="label">HOLD</div>
                <div class="value">${(probs.HOLD !== undefined ? (probs.HOLD * 100).toFixed(1) : '0.0')}%</div>
            </div>
        `;
        document.getElementById('aiProbabilities').innerHTML = probsHtml;
    } else {
        document.getElementById('aiSignalCard').style.display = 'none';
    }

    // Final signal (safe access)
    const finalSignalObj = data.final_signal || {};
    const finalSignal = finalSignalObj.signal || 'N/A';
    updateSignalBadge('finalSignalBadge', finalSignal);
    let finalConfRaw = Number(finalSignalObj.confidence) || 0;
    let finalConfidence = finalConfRaw > 1 ? finalConfRaw : (finalConfRaw * 100);
    finalConfidence = finalConfidence.toFixed(1);
    document.getElementById('finalConfidenceText').textContent = finalConfidence + '%';
    document.getElementById('finalConfidenceFill').style.width = finalConfidence + '%';
}

function updateSignalBadge(elementId, signal) {
    const badge = document.getElementById(elementId);
    badge.textContent = signal;
    badge.className = 'signal-badge';
    
    if (signal === 'BUY') {
        badge.classList.add('buy');
    } else if (signal === 'SELL') {
        badge.classList.add('sell');
    } else {
        badge.classList.add('hold');
    }
}

function updateModelInfo(data) {
    const statusDiv = document.getElementById('modelStatus');
    if (data.is_trained) {
        statusDiv.textContent = 'Trained ✓';
        statusDiv.className = 'trained';
    } else {
        statusDiv.textContent = 'Not Trained';
        statusDiv.className = 'not-trained';
    }

    if (data.feature_names) {
        document.getElementById('modelFeatures').textContent = data.feature_names.join(', ');
    }

    if (data.features_importance && Object.keys(data.features_importance).length > 0) {
        const importanceHtml = Object.entries(data.features_importance)
            .map(([feature, importance]) => `<div>${feature}: ${(importance * 100).toFixed(1)}%</div>`)
            .join('');
        document.getElementById('featureImportance').innerHTML = importanceHtml;
    }
}

// ============================================
// Charts
// ============================================

function updateCharts(data) {
    const chartCanvas = document.getElementById('priceChart');
    const ctx = chartCanvas.getContext('2d');

    // Destroy existing chart if it exists
    if (priceChart) {
        priceChart.destroy();
    }

    const chartData = data.chart_data;

    // Prepare buy/sell markers for chart.js annotation plugin
    let markerAnnotations = [];
    if (chartData.markers && Array.isArray(chartData.markers)) {
        chartData.markers.forEach(marker => {
            markerAnnotations.push({
                type: 'point',
                xValue: chartData.dates[marker.index],
                yValue: marker.price,
                backgroundColor: marker.type === 'BUY' ? '#10b981' : '#ef4444',
                radius: 7,
                borderWidth: 2,
                borderColor: '#fff',
                label: {
                    display: true,
                    content: marker.type,
                    color: '#fff',
                    font: { weight: 'bold' },
                },
            });
        });
    }

    priceChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: chartData.dates,
            datasets: [
                {
                    label: 'Close Price',
                    data: chartData.close,
                    borderColor: '#6366f1',
                    backgroundColor: 'rgba(99, 102, 241, 0.1)',
                    borderWidth: 2,
                    fill: true,
                    tension: 0.4,
                    pointRadius: 0,
                    pointHoverRadius: 5,
                    yAxisID: 'y',
                },
                {
                    label: 'EMA 20',
                    data: chartData.ema_20,
                    borderColor: '#10b981',
                    borderWidth: 2,
                    fill: false,
                    tension: 0.4,
                    pointRadius: 0,
                    yAxisID: 'y',
                },
                {
                    label: 'EMA 50',
                    data: chartData.ema_50,
                    borderColor: '#f59e0b',
                    borderWidth: 2,
                    fill: false,
                    tension: 0.4,
                    pointRadius: 0,
                    yAxisID: 'y',
                },
                {
                    label: 'RSI',
                    data: chartData.rsi,
                    borderColor: '#8b5cf6',
                    borderWidth: 2,
                    fill: false,
                    tension: 0.4,
                    pointRadius: 0,
                    yAxisID: 'y1',
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            interaction: {
                mode: 'index',
                intersect: false,
            },
            plugins: {
                legend: {
                    display: true,
                    labels: {
                        color: '#cbd5e1',
                        font: {
                            size: 12,
                        },
                    },
                },
                tooltip: {
                    backgroundColor: 'rgba(0, 0, 0, 0.8)',
                    titleColor: '#f1f5f9',
                    bodyColor: '#cbd5e1',
                    borderColor: '#475569',
                    borderWidth: 1,
                },
                annotation: {
                    annotations: markerAnnotations
                },
            },
            scales: {
                y: {
                    type: 'linear',
                    display: true,
                    position: 'left',
                    title: {
                        display: true,
                        text: 'Price (₹)',
                        color: '#cbd5e1',
                    },
                    ticks: {
                        color: '#94a3b8',
                    },
                    grid: {
                        color: 'rgba(71, 85, 105, 0.2)',
                    },
                },
                y1: {
                    type: 'linear',
                    display: true,
                    position: 'right',
                    title: {
                        display: true,
                        text: 'RSI',
                        color: '#cbd5e1',
                    },
                    min: 0,
                    max: 100,
                    ticks: {
                        color: '#94a3b8',
                    },
                    grid: {
                        drawOnChartArea: false,
                    },
                },
                x: {
                    ticks: {
                        color: '#94a3b8',
                    },
                    grid: {
                        color: 'rgba(71, 85, 105, 0.2)',
                    },
                },
            },
        },
        plugins: [window.ChartAnnotationPlugin].filter(Boolean),
    });
}

// ============================================
// Utility Functions
// ============================================

function formatNumber(num) {
    if (num >= 1000000) {
        return (num / 1000000).toFixed(2) + 'M';
    } else if (num >= 1000) {
        return (num / 1000).toFixed(2) + 'K';
    }
    return num.toString();
}

function showError(message) {
    const errorDiv = document.getElementById('errorMessage');
    errorDiv.textContent = message;
    errorDiv.style.display = 'block';
}

// Refresh health status periodically
setInterval(checkHealthStatus, 60000);
