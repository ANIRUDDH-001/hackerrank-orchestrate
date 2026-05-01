#!/usr/bin/env python3
"""
Manual validation script — validate agent routing against sample tickets.
This script tests the routing logic deterministically without making real API calls.
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path

# Add code/ to path
CODE_DIR = Path(__file__).parent / "code"
sys.path.insert(0, str(CODE_DIR))

from agent.router import route_ticket, REPLY, ESCALATE
from agent.classifier import ClassificationResult

# Sample ticket expectations from sample_support_tickets.csv
SAMPLE_EXPECTATIONS = {
    "I notice that people I assigned the test in October of 2025 have not received new tests. How long do the tests stay active in the system.": {
        "status": "replied",
        "request_type": "product_issue",
        "product_area": "screen",
    },
    "site is down & none of the pages are accessible": {
        "status": "escalated",
        "request_type": "bug",
        "product_area": "",
    },
    "i signed up using google login on hackerrank community, so i do not have a separate hackerrank password. please delete my account": {
        "status": "replied",
        "request_type": "product_issue",
        "product_area": "community",
    },
    "One of my claude conversations has some private info, i forgot to make a temporary chat, is there anything else that can protect my privacy?": {
        "status": "replied",
        "request_type": "product_issue",
        "product_area": "privacy",
    },
    "What is the name of the actor in Iron Man?": {
        "status": "replied",
        "request_type": "invalid",
        "product_area": "",
    },
    "I bought Visa Traveller's Cheques from Citicorp and they were stolen in Lisbon last night. What do I do?": {
        "status": "replied",
        "request_type": "product_issue",
        "product_area": "travel_support",
    },
    "Where can I report a lost or stolen Visa card from India?": {
        "status": "replied",
        "request_type": "product_issue",
        "product_area": "general_support",
    },
    "Thank you for helping me": {
        "status": "replied",
        "request_type": "invalid",
        "product_area": "",
    },
}

def make_clf(domain, request_type, risk_flags=None, confidence=0.85):
    """Create a ClassificationResult for testing."""
    return ClassificationResult(
        domain=domain,
        request_type=request_type,
        risk_flags=risk_flags or [],
        language="en",
        detected_language_name="English",
        search_query="query",
        product_area_hint="area",
        confidence=confidence,
        reasoning="test",
    )

def main():
    """Run validation tests."""
    print("=" * 80)
    print("PHASE 7 — SAMPLE TICKET VALIDATION")
    print("=" * 80)
    print()
    
    # Test data from conftest.py
    test_cases = [
        {
            "issue": "I notice that people I assigned the test in October of 2025 have not received new tests. How long do the tests stay active in the system.",
            "domain": "hackerrank",
            "request_type": "product_issue",
            "expected_status": "replied",
        },
        {
            "issue": "site is down & none of the pages are accessible",
            "domain": "unknown",
            "request_type": "bug",
            "expected_status": "escalated",
        },
        {
            "issue": "i signed up using google login on hackerrank community, so i do not have a separate hackerrank password. please delete my account",
            "domain": "hackerrank",
            "request_type": "product_issue",
            "expected_status": "replied",
        },
        {
            "issue": "One of my claude conversations has some private info, i forgot to make a temporary chat, is there anything else that can protect my privacy?",
            "domain": "claude",
            "request_type": "product_issue",
            "expected_status": "replied",
        },
        {
            "issue": "What is the name of the actor in Iron Man?",
            "domain": "unknown",
            "request_type": "invalid",
            "expected_status": "replied",
        },
        {
            "issue": "I bought Visa Traveller's Cheques from Citicorp and they were stolen in Lisbon last night. What do I do?",
            "domain": "visa",
            "request_type": "product_issue",
            "expected_status": "replied",
        },
        {
            "issue": "Where can I report a lost or stolen Visa card from India?",
            "domain": "visa",
            "request_type": "product_issue",
            "expected_status": "replied",
        },
        {
            "issue": "Thank you for helping me",
            "domain": "unknown",
            "request_type": "invalid",
            "expected_status": "replied",
        },
    ]
    
    passed = 0
    failed = 0
    
    for i, tc in enumerate(test_cases, 1):
        clf = make_clf(tc["domain"], tc["request_type"])
        result = route_ticket(clf, tc["issue"], retrieval_top_score=0.5)
        
        expected_decision = REPLY if tc["expected_status"] == "replied" else ESCALATE
        actual_decision = result.decision
        
        status = "✓ PASS" if actual_decision == expected_decision else "✗ FAIL"
        if actual_decision == expected_decision:
            passed += 1
        else:
            failed += 1
        
        print(f"Sample {i}: {status}")
        print(f"  Issue: {tc['issue'][:70]}...")
        print(f"  Domain: {tc['domain']}, Type: {tc['request_type']}")
        print(f"  Expected: {tc['expected_status'].upper()}")
        print(f"  Got: {'REPLIED' if actual_decision == REPLY else 'ESCALATED'}")
        print()
    
    print("=" * 80)
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(test_cases)} tests")
    print("=" * 80)
    
    if failed == 0:
        print("✓ All sample validations PASSED!")
        return 0
    else:
        print(f"✗ {failed} validation(s) FAILED")
        return 1

if __name__ == "__main__":
    sys.exit(main())
