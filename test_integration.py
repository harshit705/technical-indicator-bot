#!/usr/bin/env python3
"""
Quick integration test for professional trading modules
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from main import TechnicalIndicatorBot

def test_professional_integration():
    """Test that professional modules are initialized and working"""
    print("\n" + "="*80)
    print("INTEGRATION TEST: Professional Trading Modules")
    print("="*80)
    
    try:
        # Initialize bot
        print("\n✓ Initializing bot...")
        bot = TechnicalIndicatorBot()
        
        # Check that professional modules are initialized
        print("\n✓ Checking professional modules...")
        assert hasattr(bot, 'pro_signal_engine'), "Missing ProfessionalSignalEngine"
        print("  ✓ ProfessionalSignalEngine initialized")
        
        assert hasattr(bot, 'risk_manager'), "Missing RiskManager"
        print("  ✓ RiskManager initialized")
        
        assert hasattr(bot, 'position_sizer'), "Missing PositionSizer"
        print("  ✓ PositionSizer initialized")
        
        assert hasattr(bot, 'mtf_filter'), "Missing MultiTimeframeFilter"
        print("  ✓ MultiTimeframeFilter initialized")
        
        # Test analyzing a stock
        print("\n✓ Testing stock analysis...")
        print("  Analyzing RELIANCE.NS...")
        result = bot.analyze_stock("RELIANCE.NS")
        
        # Verify result structure
        print("\n✓ Verifying result structure...")
        assert "professional_signal" in result, "Missing professional_signal in result"
        print("  ✓ Professional signal included")
        
        assert "risk_management" in result, "Missing risk_management in result"
        print("  ✓ Risk management data included")
        
        assert "position_sizing" in result, "Missing position_sizing in result"
        print("  ✓ Position sizing data included")
        
        # Show signal details
        pro_sig = result.get('professional_signal', {})
        print(f"\n📊 Signal: {pro_sig.get('signal')}")
        print(f"   Buy Score: {pro_sig.get('buy_score'):.2f}%")
        print(f"   Sell Score: {pro_sig.get('sell_score'):.2f}%")
        print(f"   Confidence: {pro_sig.get('confidence'):.2f}%")
        
        risk = result.get('risk_management')
        if risk:
            print(f"\n💰 Risk Management:")
            print(f"   Entry: ₹{risk.get('entry_price'):.2f}")
            print(f"   Stop Loss: ₹{risk.get('stop_loss'):.2f}")
            print(f"   Take Profit: ₹{risk.get('take_profit'):.2f}")
            print(f"   R:R Ratio: {risk.get('risk_reward_ratio'):.2f}")
        
        pos = result.get('position_sizing')
        if pos:
            print(f"\n📈 Position Sizing:")
            print(f"   Quantity: {pos.get('quantity')}")
            print(f"   Position Value: ₹{pos.get('position_value'):.2f}")
            print(f"   Position %: {pos.get('position_percent'):.2f}%")
        
        print("\n" + "="*80)
        print("✅ INTEGRATION TEST PASSED!")
        print("="*80 + "\n")
        
        return True
        
    except Exception as e:
        print(f"\n❌ INTEGRATION TEST FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_professional_integration()
    sys.exit(0 if success else 1)
