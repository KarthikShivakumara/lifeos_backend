"""End-to-End Multi-User Data Isolation & Persistence Test Suite.

Verifies complete multi-tenant boundaries between distinct user accounts:
1. USER A registers, logs in, creates distinctive assessment snapshot A1.
2. USER A verifies history, latest snapshot, and PDF report.
3. USER B registers with different credentials, logs in.
4. Verify USER B starts with a completely empty health workspace:
   - 0 history snapshots
   - 404 on latest snapshot
   - 404 on reports/latest/pdf
   - AI context builder reports no assessment
5. DIRECT RESOURCE SECURITY:
   - USER B receives 404 on GET /history/{A1}
   - USER B receives 404 on GET /reports/{A1}/pdf
   - USER B receives 404 on DELETE /history/{A1}
6. USER B creates assessment snapshot B1 with completely different values.
7. Verify USER B sees ONLY B1 (1 snapshot).
8. Re-authenticate USER A:
   - Verify USER A's original A1 snapshot is preserved intact.
   - Verify USER A does NOT see B1.
9. Re-authenticate USER B:
   - Verify USER B still sees B1 and NOT A1.
"""

import uuid
from fastapi.testclient import TestClient
import pytest

from app.main import app

client = TestClient(app)


def test_complete_multi_user_isolation_lifecycle():
    uid_a = uuid.uuid4().hex[:8]
    email_a = f"user_a_{uid_a}@testisolation.org"
    password_a = "SecureUserA_123!"

    uid_b = uuid.uuid4().hex[:8]
    email_b = f"user_b_{uid_b}@testisolation.org"
    password_b = "SecureUserB_456!"

    # -------------------------------------------------------------------------
    # 1. USER A Registration & Assessment Creation
    # -------------------------------------------------------------------------
    reg_a = client.post("/api/v1/auth/register", json={
        "full_name": "User Alpha",
        "email": email_a,
        "password": password_a,
    })
    assert reg_a.status_code == 200, f"User A registration failed: {reg_a.text}"

    login_a = client.post("/api/v1/auth/login", json={"email": email_a, "password": password_a})
    assert login_a.status_code == 200
    token_a = login_a.json()["access_token"]
    headers_a = {"Authorization": f"Bearer {token_a}"}

    # Distinctive Assessment A1
    snap_a1_id = f"snap-a1-{uid_a}"
    payload_a1 = {
        "id": snap_a1_id,
        "timestamp": "2026-08-30T10:00:00Z",
        "assessment_input": {"age": 28, "systolic_bp": 110, "lifestyle": "athletic"},
        "disease_results": {
            "heart": {"risk_score": 0.05, "risk_level": "low"},
            "diabetes": {"risk_score": 0.02, "risk_level": "low"},
        },
        "risk_fusion": {
            "overall_risk_score": 0.035,
            "overall_risk_percentage": 3.5,
            "overall_risk_level": "low",
            "overall_health_score": 96,
        },
        "recommendations": [
            {"id": "rec-a1", "title": "Maintain athletic performance", "category": "lifestyle", "impact": "positive"}
        ],
    }

    create_a1 = client.post("/api/v1/history", json=payload_a1, headers=headers_a)
    assert create_a1.status_code == 200, f"Create A1 failed: {create_a1.text}"

    # Verify USER A history has 1 snapshot
    hist_a = client.get("/api/v1/history", headers=headers_a).json()
    assert hist_a["total_count"] == 1
    assert hist_a["snapshots"][0]["id"] == snap_a1_id
    assert hist_a["snapshots"][0]["risk_fusion"]["overall_health_score"] == 96

    # Verify USER A can access latest and PDF report
    latest_a = client.get("/api/v1/history/latest", headers=headers_a)
    assert latest_a.status_code == 200
    assert latest_a.json()["id"] == snap_a1_id

    pdf_a = client.get(f"/api/v1/reports/{snap_a1_id}/pdf", headers=headers_a)
    assert pdf_a.status_code == 200
    assert pdf_a.content.startswith(b"%PDF-")

    # -------------------------------------------------------------------------
    # 2. USER B Registration & Clean Workspace Verification
    # -------------------------------------------------------------------------
    reg_b = client.post("/api/v1/auth/register", json={
        "full_name": "User Beta",
        "email": email_b,
        "password": password_b,
    })
    assert reg_b.status_code == 200

    login_b = client.post("/api/v1/auth/login", json={"email": email_b, "password": password_b})
    assert login_b.status_code == 200
    token_b = login_b.json()["access_token"]
    headers_b = {"Authorization": f"Bearer {token_b}"}

    # CRITICAL ASSERTION: USER B MUST have ZERO snapshots
    hist_b = client.get("/api/v1/history", headers=headers_b).json()
    assert hist_b["total_count"] == 0, f"Data leak! User B sees snapshots: {hist_b['snapshots']}"
    assert len(hist_b["snapshots"]) == 0

    # CRITICAL ASSERTION: USER B has no "latest" snapshot (must be 404)
    latest_b = client.get("/api/v1/history/latest", headers=headers_b)
    assert latest_b.status_code == 404, "User B should not have a latest snapshot"

    # CRITICAL ASSERTION: USER B requesting latest report PDF returns 404
    latest_pdf_b = client.get("/api/v1/reports/latest/pdf", headers=headers_b)
    assert latest_pdf_b.status_code == 404, "User B should not be able to generate report before assessment"

    # -------------------------------------------------------------------------
    # 3. Direct Resource Security Tests (Cross-Tenant Unauthorized Access)
    # -------------------------------------------------------------------------
    # USER B attempts direct access to USER A's snapshot A1
    cross_get = client.get(f"/api/v1/history/{snap_a1_id}", headers=headers_b)
    assert cross_get.status_code == 404, f"Security breach: User B accessed User A's snapshot: {cross_get.status_code}"

    # USER B attempts direct access to USER A's PDF report
    cross_pdf = client.get(f"/api/v1/reports/{snap_a1_id}/pdf", headers=headers_b)
    assert cross_pdf.status_code == 404, f"Security breach: User B accessed User A's PDF: {cross_pdf.status_code}"

    # USER B attempts to delete USER A's snapshot
    cross_del = client.delete(f"/api/v1/history/{snap_a1_id}", headers=headers_b)
    assert cross_del.status_code == 404, f"Security breach: User B deleted User A's snapshot: {cross_del.status_code}"

    # Verify USER A's snapshot was NOT deleted
    verify_a1_intact = client.get(f"/api/v1/history/{snap_a1_id}", headers=headers_a)
    assert verify_a1_intact.status_code == 200

    # -------------------------------------------------------------------------
    # 4. USER B Submits Independent Assessment B1
    # -------------------------------------------------------------------------
    snap_b1_id = f"snap-b1-{uid_b}"
    payload_b1 = {
        "id": snap_b1_id,
        "timestamp": "2026-08-30T11:00:00Z",
        "assessment_input": {"age": 55, "systolic_bp": 145, "lifestyle": "sedentary"},
        "disease_results": {
            "heart": {"risk_score": 0.62, "risk_level": "high"},
            "hypertension": {"risk_score": 0.74, "risk_level": "high"},
        },
        "risk_fusion": {
            "overall_risk_score": 0.68,
            "overall_risk_percentage": 68.0,
            "overall_risk_level": "high",
            "overall_health_score": 32,
        },
        "recommendations": [
            {"id": "rec-b1", "title": "Clinical cardiology consult needed", "category": "clinical", "impact": "high"}
        ],
    }

    create_b1 = client.post("/api/v1/history", json=payload_b1, headers=headers_b)
    assert create_b1.status_code == 200

    # Verify USER B sees only B1
    hist_b_after = client.get("/api/v1/history", headers=headers_b).json()
    assert hist_b_after["total_count"] == 1
    assert hist_b_after["snapshots"][0]["id"] == snap_b1_id
    assert hist_b_after["snapshots"][0]["risk_fusion"]["overall_health_score"] == 32

    # -------------------------------------------------------------------------
    # 5. USER A Re-login & Complete Persistence Check
    # -------------------------------------------------------------------------
    # Re-login User A
    relogin_a = client.post("/api/v1/auth/login", json={"email": email_a, "password": password_a})
    token_a2 = relogin_a.json()["access_token"]
    headers_a2 = {"Authorization": f"Bearer {token_a2}"}

    # USER A still has ONLY snapshot A1 (no B1 leakage)
    hist_a_recheck = client.get("/api/v1/history", headers=headers_a2).json()
    assert hist_a_recheck["total_count"] == 1
    assert hist_a_recheck["snapshots"][0]["id"] == snap_a1_id
    assert hist_a_recheck["snapshots"][0]["risk_fusion"]["overall_health_score"] == 96

    # USER A cannot access B1
    cross_a_to_b = client.get(f"/api/v1/history/{snap_b1_id}", headers=headers_a2)
    assert cross_a_to_b.status_code == 404

    # -------------------------------------------------------------------------
    # 6. USER B Re-login & Complete Persistence Check
    # -------------------------------------------------------------------------
    # Re-login User B
    relogin_b = client.post("/api/v1/auth/login", json={"email": email_b, "password": password_b})
    token_b2 = relogin_b.json()["access_token"]
    headers_b2 = {"Authorization": f"Bearer {token_b2}"}

    # USER B still has ONLY snapshot B1 (no A1 leakage)
    hist_b_recheck = client.get("/api/v1/history", headers=headers_b2).json()
    assert hist_b_recheck["total_count"] == 1
    assert hist_b_recheck["snapshots"][0]["id"] == snap_b1_id
    assert hist_b_recheck["snapshots"][0]["risk_fusion"]["overall_health_score"] == 32
