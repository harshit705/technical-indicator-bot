#!/usr/bin/env python3
"""
Quick Start Test Script
Verifies all components are working correctly
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test all imports"""
    try:
        from app.config import STOCK_SYMBOLS, INDICATORS, API_CONFIG
        from app.data_fetcher import DataFetcher
        from app.indicators import TechnicalIndicators
        from app.signal_engine import SignalEngine
        from ai.ai_model import AIModel
        from app.logger import setup_logging, get_logger
        print("✓ All imports successful")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_config():
    """Test configuration loading"""
    try:
        from app.config import STOCK_SYMBOLS, INDICATORS, API_CONFIG, FLASK_CONFIG
        assert len(STOCK_SYMBOLS) == 8, f"Expected 8 stocks, got {len(STOCK_SYMBOLS)}"
        assert 'RSI' in INDICATORS, "RSI not configured"
        assert 'EMA' in INDICATORS, "EMA not configured"
        assert 'MACD' in INDICATORS, "MACD not configured"
        # API key is optional - don't require it
        print(f"✓ Configuration valid")
        print(f"  - Stocks: {len(STOCK_SYMBOLS)}")
        print(f"  - Indicators: {list(INDICATORS.keys())}")
        api_key = API_CONFIG.get('alpha_vantage_key', '')
        print(f"  - API key loaded: {bool(api_key)}")
        return True
    except Exception as e:
        print(f"✗ Config error: {e}")
        return False

def test_components():
    """Test component instantiation"""
    try:
        from app.data_fetcher import DataFetcher
        from app.signal_engine import SignalEngine
        from ai.ai_model import AIModel
        from app.indicators import TechnicalIndicators
        from app.config import INDICATORS
        
        # Test DataFetcher
        df = DataFetcher(lookback_days=500)
        print("✓ DataFetcher initialized")
        
        # Test SignalEngine
        se = SignalEngine(
            rsi_overbought=INDICATORS['RSI']['overbought'],
            rsi_oversold=INDICATORS['RSI']['oversold']
        )
        print("✓ SignalEngine initialized")
        
        # Test AIModel
        ai = AIModel()
        print("✓ AIModel initialized")
        
        # Test TechnicalIndicators
        print("✓ TechnicalIndicators module loaded")
        
        return True
    except Exception as e:
        print(f"✗ Component error: {e}")
        return False

def test_directories():
    """Test required directories exist"""
    try:
        dirs = ['models', 'cache', 'logs', 'ai', 'app', 'dashboard']
        project_root = Path(__file__).parent
        for d in dirs:
            dir_path = project_root / d
            if not dir_path.exists():
                print(f"  (Creating {d} directory)")
                dir_path.mkdir(exist_ok=True)
        print("✓ All required directories ready")
        return True
    except Exception as e:
        print(f"✗ Directory error: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 60)
    print("QUICK START TEST SUITE")
    print("=" * 60 + "\n")
    
    tests = [
        ("Imports", test_imports),
        ("Directories", test_directories),
        ("Configuration", test_config),
        ("Components", test_components),
    ]
    
    results = []
    for name, test_func in tests:
        print(f"\n[TEST] {name}...")
        try:
            result = test_func()
            results.append(result)
        except Exception as e:
            print(f"✗ Unexpected error: {e}")
            results.append(False)
    
    print("\n" + "=" * 60)
    if all(results):
        print("✅ ALL TESTS PASSED - PROJECT IS READY TO USE!")
        print("=" * 60)
        print("\nNext steps:")
        print("1. Train model:   python ai/train.py")
        print("2. Analyze:       python main.py --mode analyze")
        print("3. Dashboard:     python main.py --mode dashboard")
        print("=" * 60)
        return 0
    else:
        print("❌ SOME TESTS FAILED - SEE ERRORS ABOVE")
        print("=" * 60)
        return 1

if __name__ == '__main__':
    sys.exit(main())
