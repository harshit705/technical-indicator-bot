"""
Backtesting Report Generation
Creates comprehensive HTML and CSV reports from backtest results
"""

import logging
from typing import Optional
from pathlib import Path
import pandas as pd
from datetime import datetime
import json

from app.logger import get_logger
from .metrics import BacktestMetrics

logger = get_logger(__name__)


class BacktestReport:
    """Generate professional backtest reports"""
    
    def __init__(self, metrics: BacktestMetrics, symbol: str = "UNKNOWN"):
        """
        Initialize report generator
        
        Args:
            metrics: BacktestMetrics instance
            symbol: Stock symbol for report header
        """
        self.metrics = metrics
        self.symbol = symbol
        self.timestamp = datetime.now()
    
    def generate_html_report(self, filepath: str) -> None:
        """
        Generate HTML report
        
        Args:
            filepath: Path to save HTML report
        """
        try:
            html = self._build_html()
            Path(filepath).write_text(html)
            logger.info(f"HTML report generated: {filepath}")
        except Exception as e:
            logger.error(f"Failed to generate HTML report: {str(e)}")
    
    def generate_json_report(self, filepath: str) -> None:
        """
        Generate JSON report
        
        Args:
            filepath: Path to save JSON report
        """
        try:
            report_data = {
                'symbol': self.symbol,
                'timestamp': self.timestamp.isoformat(),
                'metrics': self.metrics.to_dict(),
            }
            
            with open(filepath, 'w') as f:
                json.dump(report_data, f, indent=2)
            
            logger.info(f"JSON report generated: {filepath}")
        except Exception as e:
            logger.error(f"Failed to generate JSON report: {str(e)}")
    
    def _build_html(self) -> str:
        """Build HTML report string"""
        m = self.metrics
        
        html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Backtesting Report - {self.symbol}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            margin: 0;
            padding: 20px;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 12px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        .header h1 {{
            margin: 0;
            font-size: 2.5em;
        }}
        .header p {{
            margin: 10px 0 0 0;
            opacity: 0.9;
        }}
        .content {{
            padding: 40px;
        }}
        .section {{
            margin-bottom: 40px;
        }}
        .section h2 {{
            color: #333;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .metric-card {{
            background: #f8f9fa;
            border-left: 4px solid #667eea;
            padding: 20px;
            border-radius: 8px;
        }}
        .metric-card h3 {{
            margin: 0 0 10px 0;
            color: #667eea;
            font-size: 0.9em;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .metric-card .value {{
            font-size: 1.8em;
            font-weight: bold;
            color: #333;
        }}
        .metric-card.positive .value {{
            color: #28a745;
        }}
        .metric-card.negative .value {{
            color: #dc3545;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 20px;
        }}
        table th {{
            background: #667eea;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: 600;
        }}
        table td {{
            padding: 12px;
            border-bottom: 1px solid #ddd;
        }}
        table tr:hover {{
            background: #f8f9fa;
        }}
        .footer {{
            background: #f8f9fa;
            padding: 20px;
            text-align: center;
            color: #666;
            border-top: 1px solid #ddd;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Backtesting Report</h1>
            <p>Symbol: {self.symbol}</p>
            <p>Generated: {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
        
        <div class="content">
            <!-- Performance Metrics -->
            <div class="section">
                <h2>Performance Metrics</h2>
                <div class="metrics-grid">
                    <div class="metric-card {'positive' if m.total_return > 0 else 'negative'}">
                        <h3>Total Return</h3>
                        <div class="value">{m.total_return_pct:+.2f}%</div>
                    </div>
                    <div class="metric-card {'positive' if m.total_pnl > 0 else 'negative'}">
                        <h3>Profit/Loss</h3>
                        <div class="value">${m.total_pnl:,.2f}</div>
                    </div>
                    <div class="metric-card">
                        <h3>Final Capital</h3>
                        <div class="value">${m.final_capital:,.2f}</div>
                    </div>
                    <div class="metric-card">
                        <h3>CAGR</h3>
                        <div class="value">{m.cagr:.2f}%</div>
                    </div>
                </div>
            </div>
            
            <!-- Trade Statistics -->
            <div class="section">
                <h2>Trade Statistics</h2>
                <div class="metrics-grid">
                    <div class="metric-card">
                        <h3>Total Trades</h3>
                        <div class="value">{m.total_trades}</div>
                    </div>
                    <div class="metric-card positive">
                        <h3>Winning Trades</h3>
                        <div class="value">{m.winning_trades}</div>
                    </div>
                    <div class="metric-card negative">
                        <h3>Losing Trades</h3>
                        <div class="value">{m.losing_trades}</div>
                    </div>
                    <div class="metric-card">
                        <h3>Win Rate</h3>
                        <div class="value">{m.win_rate:.2f}%</div>
                    </div>
                    <div class="metric-card">
                        <h3>Profit Factor</h3>
                        <div class="value">{m.profit_factor:.2f}</div>
                    </div>
                    <div class="metric-card">
                        <h3>Average Win</h3>
                        <div class="value">${m.avg_win:,.2f}</div>
                    </div>
                    <div class="metric-card">
                        <h3>Average Loss</h3>
                        <div class="value">${m.avg_loss:,.2f}</div>
                    </div>
                    <div class="metric-card">
                        <h3>Max Consecutive Wins</h3>
                        <div class="value">{m.consecutive_wins}</div>
                    </div>
                </div>
            </div>
            
            <!-- Risk Metrics -->
            <div class="section">
                <h2>Risk Analysis</h2>
                <div class="metrics-grid">
                    <div class="metric-card">
                        <h3>Max Drawdown</h3>
                        <div class="value">{m.max_drawdown:.2f}%</div>
                    </div>
                    <div class="metric-card">
                        <h3>Current Drawdown</h3>
                        <div class="value">{m.current_drawdown:.2f}%</div>
                    </div>
                    <div class="metric-card">
                        <h3>Sharpe Ratio</h3>
                        <div class="value">{m.sharpe_ratio:.2f}</div>
                    </div>
                    <div class="metric-card">
                        <h3>Sortino Ratio</h3>
                        <div class="value">{m.sortino_ratio:.2f}</div>
                    </div>
                </div>
            </div>
            
            <!-- Summary Table -->
            <div class="section">
                <h2>Summary</h2>
                <table>
                    <tr>
                        <th>Metric</th>
                        <th>Value</th>
                    </tr>
                    <tr>
                        <td>Initial Capital</td>
                        <td>${m.initial_capital:,.2f}</td>
                    </tr>
                    <tr>
                        <td>Final Capital</td>
                        <td>${m.final_capital:,.2f}</td>
                    </tr>
                    <tr>
                        <td>Total Return</td>
                        <td>{m.total_return_pct:+.2f}%</td>
                    </tr>
                    <tr>
                        <td>Trading Days</td>
                        <td>{m.trading_days}</td>
                    </tr>
                </table>
            </div>
        </div>
        
        <div class="footer">
            <p>Professional Backtesting Report | Generated on {self.timestamp.strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
    </div>
</body>
</html>
"""
        return html
