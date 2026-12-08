def estimate_fare(distance_km: float, waiting_minutes: float, is_night: bool = False) -> int:
    """
    Estimate Ahmedabad auto-rickshaw fare in INR:
    - Rs 30 for the first 1.5 km
    - Rs 14 per extra km beyond 1.5 km
    - Rs 2 per waiting minute
    - 25% night surcharge if is_night is True
    - Rounded to the nearest rupee
    """
    if distance_km < 0 or waiting_minutes < 0:
        raise ValueError("distance_km and waiting_minutes must be non-negative.")

    base_fare = 30.0
    extra_km = max(0.0, distance_km - 1.5)
    fare = base_fare + (extra_km * 14.0) + (waiting_minutes * 2.0)

    if is_night:
        fare *= 1.25

    return int(round(fare))


def split_fare(total: float, riders: int) -> float:
    """Split the total fare equally among the given number of riders (rounded to 2 decimals)."""
    if total < 0:
        raise ValueError("total must be non-negative.")
    if riders <= 0:
        raise ValueError("riders must be at least 1.")
    return round(total / riders, 2)


def tip_suggestion(total: float) -> int:
    """Suggest a tip of 5% of total fare (rounded to nearest rupee), with a minimum of Rs 5."""
    if total < 0:
        raise ValueError("total must be non-negative.")
    return max(5, int(round(total * 0.05)))


if __name__ == "__main__":
    # 6 assert verification cases
    # Case 1: Short daytime ride within base 1.5 km, no waiting -> Rs 30
    assert estimate_fare(1.2, 0, False) == 30, "Case 1 failed"

    # Case 2: Daytime ride 5.5 km, 4 min waiting -> 30 + (4 * 14) + (4 * 2) = 94
    assert estimate_fare(5.5, 4, False) == 94, "Case 2 failed"

    # Case 3: Night ride 7.2 km, 6 min waiting -> (30 + 5.7*14 + 12) * 1.25 = 121.8 * 1.25 = 152.25 -> 152
    assert estimate_fare(7.2, 6, True) == 152, "Case 3 failed"

    # Case 4: Split fare among 3 riders -> 152 / 3 = 50.67
    assert split_fare(152, 3) == 50.67, "Case 4 failed"

    # Case 5: Tip suggestion for small fare (5% of 60 = 3 -> minimum Rs 5)
    assert tip_suggestion(60) == 5, "Case 5 failed"

    # Case 6: Tip suggestion for larger fare (5% of 240 = 12)
    assert tip_suggestion(240) == 12, "Case 6 failed"

    print("All 6 assert test cases passed!")
    print(" - estimate_fare(1.2, 0, False) =", estimate_fare(1.2, 0, False))
    print(" - estimate_fare(5.5, 4, False) =", estimate_fare(5.5, 4, False))
    print(" - estimate_fare(7.2, 6, True)  =", estimate_fare(7.2, 6, True))
    print(" - split_fare(152, 3)           =", split_fare(152, 3))
    print(" - tip_suggestion(60)           =", tip_suggestion(60))
    print(" - tip_suggestion(240)          =", tip_suggestion(240))
