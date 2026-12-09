# Section B - Task 4: Multi-Agent Order Lifecycle System
import time


class OrderAgent:
    def process(self, data):
        time.sleep(0.05)
        return {
            "order_id": data["order_id"],
            "customer": data["customer"],
            "restaurant": data["restaurant"],
            "items": data["items"],
            "total_amount": data["total_amount"],
            "status": "Confirmed",
        }


class DispatchAgent:
    def __init__(self):
        self.partners = [
            {"name": "Ramesh K.", "vehicle": "Bike", "eta_mins": 22},
            {"name": "Suresh P.", "vehicle": "Scooter", "eta_mins": 28},
            {"name": "Neha S.", "vehicle": "EV Bike", "eta_mins": 18},
        ]
        self._idx = 0

    def process(self, data):
        time.sleep(0.05)
        partner = self.partners[self._idx % len(self.partners)]
        self._idx += 1
        return {
            "order_id": data["order_id"],
            "partner_name": partner["name"],
            "vehicle": partner["vehicle"],
            "eta_mins": partner["eta_mins"],
            "dispatch_status": "Assigned",
        }


class SupportAgent:
    def process(self, data):
        time.sleep(0.05)
        feedback = data["feedback"].lower()

        if any(w in feedback for w in ["refund", "rotten", "food poisoning", "rude", "never arrived"]):
            classification = "escalate"
            technique = "fine_tuned"
            action = "Escalate to senior support and trigger fine-tuned policy handler."
        elif any(w in feedback for w in ["late", "cold", "missing", "wrong", "spill"]):
            classification = "complaint"
            technique = "rag"
            action = "Retrieve compensation policy via RAG and issue recovery voucher."
        else:
            classification = "positive"
            technique = "prompt"
            action = "Send warm thank-you reply using prompt template."

        return {
            "feedback_classification": classification,
            "technique_selected": technique,
            "resolution": action,
        }


class Coordinator:
    def __init__(self):
        self.order_agent = OrderAgent()
        self.dispatch_agent = DispatchAgent()
        self.support_agent = SupportAgent()

    def run_lifecycle(self, customer_input, feedback):
        start = time.perf_counter()

        order_summary = self.order_agent.process(customer_input)
        dispatch_details = self.dispatch_agent.process(order_summary)
        support_output = self.support_agent.process({
            "order": order_summary,
            "dispatch": dispatch_details,
            "feedback": feedback,
        })

        elapsed = round(time.perf_counter() - start, 3)

        report = {
            "order_summary": order_summary,
            "dispatch_details": dispatch_details,
            "feedback_classification": support_output["feedback_classification"],
            "technique_selected": support_output["technique_selected"],
            "resolution": support_output["resolution"],
            "total_simulated_time_sec": elapsed,
        }

        print("=== Structured Lifecycle Report ===")
        print(f"Order Summary          : {report['order_summary']}")
        print(f"Dispatch Details       : {report['dispatch_details']}")
        print(f"Feedback Classification: {report['feedback_classification']}")
        print(f"Technique Selected     : {report['technique_selected']}")
        print(f"Resolution             : {report['resolution']}")
        print(f"Simulated Process Time : {report['total_simulated_time_sec']}s\n")
        return report


if __name__ == "__main__":
    print("=== Section B - Task 4: Multi-Agent Order Lifecycle System ===\n")

    coordinator = Coordinator()

    print("--- Scenario 1: Smooth Delivery ---")
    coordinator.run_lifecycle(
        customer_input={
            "order_id": "FD501",
            "customer": "Aarav",
            "restaurant": "Saravana Bhavan",
            "items": ["2x Masala Dosa", "1x Filter Coffee"],
            "total_amount": 340,
        },
        feedback="Food arrived hot and right on time, thank you!",
    )

    print("--- Scenario 2: Delayed & Cold Order Complaint ---")
    coordinator.run_lifecycle(
        customer_input={
            "order_id": "FD502",
            "customer": "Priya",
            "restaurant": "Spice Garden",
            "items": ["1x Paneer Tikka", "2x Butter Naan"],
            "total_amount": 480,
        },
        feedback="Delivery was 35 minutes late and the paneer arrived cold.",
    )

    print("--- Scenario 3: Severe Escalation ---")
    coordinator.run_lifecycle(
        customer_input={
            "order_id": "FD503",
            "customer": "Rohan",
            "restaurant": "Biryani Blues",
            "items": ["1x Hyderabadi Biryani"],
            "total_amount": 390,
        },
        feedback="Delivery partner was rude and my order never arrived, I want a full refund.",
    )
