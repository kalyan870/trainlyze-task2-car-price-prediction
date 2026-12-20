"""Validation checks for raw car prediction inputs."""

import unittest

from src.preprocessing import validate_prediction_input


VALID_CAR = {
    "Car_Name": "ritz",
    "Year": 2014,
    "Present_Price": 5.59,
    "Kms_Driven": 27000,
    "Fuel_Type": "Petrol",
    "Seller_Type": "Dealer",
    "Transmission": "Manual",
    "Owner": 0,
}


class PredictionInputTests(unittest.TestCase):
    def test_valid_input_keeps_expected_feature_order(self):
        row = validate_prediction_input(VALID_CAR)
        self.assertEqual(list(row.columns), list(VALID_CAR))
        self.assertEqual(row.loc[0, "Car_Name"], "ritz")

    def test_missing_feature_is_rejected(self):
        car = dict(VALID_CAR)
        del car["Fuel_Type"]
        with self.assertRaisesRegex(ValueError, "Missing features"):
            validate_prediction_input(car)

    def test_unexpected_feature_is_rejected(self):
        car = {**VALID_CAR, "Selling_Price": 4.0}
        with self.assertRaisesRegex(ValueError, "unexpected features"):
            validate_prediction_input(car)

    def test_non_numeric_value_is_rejected(self):
        car = {**VALID_CAR, "Kms_Driven": "unknown"}
        with self.assertRaises((ValueError, TypeError)):
            validate_prediction_input(car)

    def test_negative_odometer_is_rejected(self):
        car = {**VALID_CAR, "Kms_Driven": -1}
        with self.assertRaisesRegex(ValueError, "cannot be negative"):
            validate_prediction_input(car)

    def test_infinite_measurement_is_rejected(self):
        car = {**VALID_CAR, "Present_Price": float("inf")}
        with self.assertRaisesRegex(ValueError, "must be finite"):
            validate_prediction_input(car)

    def test_empty_category_is_rejected(self):
        car = {**VALID_CAR, "Fuel_Type": " "}
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            validate_prediction_input(car)


if __name__ == "__main__":
    unittest.main()
