import csv
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TXNS_CSV = os.path.join(BASE_DIR, "upi_txns.csv")


def generate_upi_txns(num_rows: int = 300) -> str:
    """Generate upi_txns.csv with 300 fictional UPI transactions using np.random.seed(42)."""
    np.random.seed(42)

    payers = [f"P{i:04d}" for i in range(1, 26)]      # P0001 .. P0025
    payees = [f"M{i:04d}" for i in range(101, 141)]   # M0101 .. M0140
    statuses = ["SUCCESS", "FAILED", "PENDING"]
    status_probs = [0.60, 0.25, 0.15]
    failed_refund_choices = ["INITIATED", "PROCESSING", "CREDITED", "PENDING_REVIEW"]

    rows = []
    for i in range(1, num_rows + 1):
        txn_id = f"TXN{i:05d}"
        payer_id = str(np.random.choice(payers))
        payee_id = str(np.random.choice(payees))
        amount_inr = int(np.random.randint(10, 5001))
        status = str(np.random.choice(statuses, p=status_probs))

        if status == "FAILED":
            refund_status = str(np.random.choice(failed_refund_choices))
        elif status == "PENDING":
            refund_status = "AWAITING_SETTLEMENT"
        else:
            refund_status = "NOT_APPLICABLE"

        rows.append({
            "txn_id": txn_id,
            "payer_id": payer_id,
            "payee_id": payee_id,
            "amount_inr": amount_inr,
            "status": status,
            "refund_status": refund_status,
        })

    with open(TXNS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["txn_id", "payer_id", "payee_id", "amount_inr", "status", "refund_status"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return TXNS_CSV


def _load_txns() -> list[dict]:
    if not os.path.exists(TXNS_CSV):
        generate_upi_txns()
    with open(TXNS_CSV, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_last_failed(payer_id: str) -> dict:
    """Return the most recent FAILED transaction for the given payer_id."""
    txns = _load_txns()
    failed = [
        row for row in txns
        if row["payer_id"].upper() == payer_id.upper() and row["status"] == "FAILED"
    ]
    if not failed:
        return {"payer_id": payer_id, "found": False, "error": "No failed transactions found."}

    last_txn = failed[-1]
    return {
        "payer_id": last_txn["payer_id"],
        "found": True,
        "txn_id": last_txn["txn_id"],
        "payee_id": last_txn["payee_id"],
        "amount_inr": int(last_txn["amount_inr"]),
        "status": last_txn["status"],
    }


def get_refund_status(txn_id: str) -> dict:
    """Return the refund_status and transaction status for a given txn_id."""
    txns = _load_txns()
    for row in txns:
        if row["txn_id"].upper() == txn_id.upper():
            return {
                "txn_id": row["txn_id"],
                "payer_id": row["payer_id"],
                "status": row["status"],
                "refund_status": row["refund_status"],
            }
    return {"txn_id": txn_id, "error": "Transaction not found."}


def calc_refund_amount(txn_id: str) -> dict:
    """Calculate the eligible refund amount in INR for a given txn_id."""
    txns = _load_txns()
    for row in txns:
        if row["txn_id"].upper() == txn_id.upper():
            amount = int(row["amount_inr"])
            status = row["status"]
            refund_amount = amount if status == "FAILED" else 0
            return {
                "txn_id": row["txn_id"],
                "status": status,
                "original_amount_inr": amount,
                "refund_amount_inr": refund_amount,
            }
    return {"txn_id": txn_id, "error": "Transaction not found."}


if __name__ == "__main__":
    path = generate_upi_txns(300)
    print(f"Generated 300 UPI transactions at {path}")

    # Test all three tools on 5 payer/txn IDs with assert
    test_payers = ["P0001", "P0005", "P0007", "P0012", "P0020"]
    for pid in test_payers:
        res_failed = find_last_failed(pid)
        assert res_failed["found"] is True, f"Expected a failed txn for {pid}"
        tid = res_failed["txn_id"]

        res_status = get_refund_status(tid)
        assert res_status["txn_id"] == tid
        assert res_status["status"] == "FAILED"
        assert res_status["refund_status"] in {"INITIATED", "PROCESSING", "CREDITED", "PENDING_REVIEW"}

        res_amount = calc_refund_amount(tid)
        assert res_amount["txn_id"] == tid
        assert res_amount["refund_amount_inr"] == res_failed["amount_inr"]
        assert 10 <= res_amount["refund_amount_inr"] <= 5000

        print(
            f"[PASS] {pid} -> {tid} | refund_status={res_status['refund_status']} "
            f"| refund_amount_inr=INR {res_amount['refund_amount_inr']}"
        )

    print("All 5 assert tests passed!")
