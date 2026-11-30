import contextlib
import io
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import app


class AskNumberTests(unittest.TestCase):
    @patch('builtins.input', side_effect=['not a number', 'nan', '-1', '11', '5.5'])
    def test_invalid_values_are_rejected_until_valid_value_is_entered(self, mock_input):
        with contextlib.redirect_stdout(io.StringIO()):
            value = app.ask_number('값', 0, 10)

        self.assertEqual(value, 5.5)
        self.assertEqual(mock_input.call_count, 5)

    @patch('builtins.input', return_value='3.25')
    def test_valid_value_is_returned(self, mock_input):
        value = app.ask_number('값', 0, 10)

        self.assertEqual(value, 3.25)
        mock_input.assert_called_once()


class ResistancePredictionTests(unittest.TestCase):
    def test_saved_model_predicts_nonnegative_finite_resistance_for_hull_one(self):
        artifact = joblib.load(app.ROOT / 'yacht_model.joblib')
        hull = app.load_hulls().iloc[0].to_dict()
        frame = pd.DataFrame([{**hull, 'froude': 0.3}])

        prediction = app.predict(artifact['model'], frame)[0]

        self.assertTrue(np.isfinite(prediction))
        self.assertGreaterEqual(prediction, 0)


if __name__ == '__main__':
    unittest.main()
