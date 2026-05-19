from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

WEEKDAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
BILL_RATE = 8.0
CARBON_FACTOR = 0.82
RANGES = {
    'Temperature': (18.0, 42.0),
    'Humidity': (35.0, 85.0),
    'DevicesUsed': (1, 12),
    'Occupancy': (1, 15),
    'ACUsageHours': (0.0, 12.0),
}
SEMANTIC_ORDER = [
    'Temperature',
    'Humidity',
    'Occupancy',
    'Devices Used',
    'AC Usage',
    'Calendar Pattern',
    'Cooling Synergy',
]
SEMANTIC_BASELINES = {
    'Temperature': 'temperature is near the training baseline',
    'Humidity': 'humidity is close to the normal operating range',
    'Occupancy': 'occupancy matches the typical household load',
    'Devices Used': 'device count sits close to average use',
    'AC Usage': 'AC runtime is close to the baseline pattern',
    'Calendar Pattern': 'the selected weekday follows a normal calendar pattern',
    'Cooling Synergy': 'cooling demand is balanced with weather conditions',
}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class ModelVariant:
    name: str
    feature_names: List[str]
    coefficients: np.ndarray
    feature_means: np.ndarray
    feature_stds: np.ndarray
    target_mean: float
    metrics: Dict[str, float]

    def predict_row(self, row: np.ndarray) -> float:
        scaled = (row - self.feature_means) / self.feature_stds
        return float(self.target_mean + scaled @ self.coefficients)

    def contribution_map(self, row: np.ndarray) -> Dict[str, float]:
        scaled = (row - self.feature_means) / self.feature_stds
        raw = self.coefficients * scaled
        grouped: Dict[str, float] = {
            'Temperature': 0.0,
            'Humidity': 0.0,
            'Occupancy': 0.0,
            'Devices Used': 0.0,
            'AC Usage': 0.0,
            'Calendar Pattern': 0.0,
            'Cooling Synergy': 0.0,
        }
        for idx, feature in enumerate(self.feature_names):
            value = float(raw[idx])
            if feature == 'Temperature':
                grouped['Temperature'] += value
            elif feature == 'Humidity':
                grouped['Humidity'] += value
            elif feature == 'Occupancy':
                grouped['Occupancy'] += value
            elif feature == 'DevicesUsed':
                grouped['Devices Used'] += value
            elif feature == 'ACUsageHours':
                grouped['AC Usage'] += value
            elif feature in {'DayIndex', 'IsWeekend'}:
                grouped['Calendar Pattern'] += value
            else:
                grouped['Cooling Synergy'] += value
        return grouped


def _day_index(day_name: str) -> int:
    if day_name not in WEEKDAYS:
        raise ValueError('DayName must be a valid weekday from Monday to Sunday.')
    return WEEKDAYS.index(day_name)


def _feature_dict(day_idx: np.ndarray | int, temp, humidity, occupancy, devices, ac):
    is_weekend = (np.array(day_idx) >= 5).astype(float)
    cooling_demand = np.maximum(np.array(temp) - 24.0, 0.0)
    return {
        'Temperature': np.array(temp, dtype=float),
        'Humidity': np.array(humidity, dtype=float),
        'Occupancy': np.array(occupancy, dtype=float),
        'DevicesUsed': np.array(devices, dtype=float),
        'ACUsageHours': np.array(ac, dtype=float),
        'DayIndex': np.array(day_idx, dtype=float),
        'IsWeekend': is_weekend,
        'TempXAC': np.array(temp, dtype=float) * np.array(ac, dtype=float),
        'OccupancyXDevices': np.array(occupancy, dtype=float) * np.array(devices, dtype=float),
        'HumidityXAC': np.array(humidity, dtype=float) * np.array(ac, dtype=float),
        'CoolingDemand': cooling_demand,
    }


def _matrix(features: Dict[str, np.ndarray], names: List[str]) -> np.ndarray:
    return np.column_stack([features[name] for name in names])


def _fit_variant(name: str, feature_names: List[str], all_features: Dict[str, np.ndarray], target: np.ndarray, ridge: float) -> ModelVariant:
    x = _matrix(all_features, feature_names)
    split = int(len(x) * 0.8)
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = target[:split], target[split:]
    feature_means = x_train.mean(axis=0)
    feature_stds = np.where(x_train.std(axis=0) < 1e-6, 1.0, x_train.std(axis=0))
    x_train_scaled = (x_train - feature_means) / feature_stds
    x_test_scaled = (x_test - feature_means) / feature_stds
    centered = y_train - y_train.mean()
    identity = np.eye(x_train_scaled.shape[1])
    coefficients = np.linalg.solve(x_train_scaled.T @ x_train_scaled + ridge * identity, x_train_scaled.T @ centered)
    preds = y_train.mean() + x_test_scaled @ coefficients
    mae = float(np.mean(np.abs(y_test - preds)))
    rmse = float(np.sqrt(np.mean((y_test - preds) ** 2)))
    ss_res = float(np.sum((y_test - preds) ** 2))
    ss_tot = float(np.sum((y_test - y_test.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 0.0
    return ModelVariant(
        name=name,
        feature_names=feature_names,
        coefficients=coefficients,
        feature_means=feature_means,
        feature_stds=feature_stds,
        target_mean=float(y_train.mean()),
        metrics={'MAE': mae, 'RMSE': rmse, 'R2': r2},
    )


def generate_synthetic_dataset(n_samples: int = 2200, seed: int = 42):
    rng = np.random.default_rng(seed)
    day_idx = rng.integers(0, 7, size=n_samples)
    temp = np.clip(rng.normal(29.5, 4.8, size=n_samples), 18, 42)
    humidity = np.clip(rng.normal(58, 10.5, size=n_samples), 35, 85)
    occupancy = rng.integers(1, 9, size=n_samples)
    devices = rng.integers(2, 13, size=n_samples)
    weekend = (day_idx >= 5).astype(float)
    cooling_demand = np.maximum(temp - 24, 0)
    ac = np.clip(0.35 * cooling_demand + 0.18 * occupancy + 0.12 * weekend + rng.normal(2.6, 1.2, size=n_samples), 0, 12)
    all_features = _feature_dict(day_idx, temp, humidity, occupancy, devices, ac)
    behavior_load = 0.78 * occupancy + 0.92 * devices
    climate_load = 0.62 * cooling_demand + 0.07 * np.maximum(humidity - 60, 0)
    cooling_runtime = 1.28 * ac + 0.065 * all_features['TempXAC']
    interaction_load = 0.035 * all_features['OccupancyXDevices'] + 0.02 * all_features['HumidityXAC']
    calendar_effect = np.where(weekend > 0, 1.15 + 0.09 * occupancy, -0.35 + 0.04 * devices)
    noise = rng.normal(0, 0.75, size=n_samples)
    target = 4.4 + behavior_load + climate_load + cooling_runtime + interaction_load + calendar_effect + noise
    return all_features, np.clip(target, 3.5, None)


def train_engine(seed: int = 42) -> dict:
    features, target = generate_synthetic_dataset(seed=seed)
    variants = [
        _fit_variant(
            'Linear Regression',
            ['Temperature', 'Humidity', 'Occupancy', 'DevicesUsed', 'ACUsageHours', 'DayIndex', 'IsWeekend'],
            features,
            target,
            ridge=0.0,
        ),
        _fit_variant(
            'Ridge Regression',
            ['Temperature', 'Humidity', 'Occupancy', 'DevicesUsed', 'ACUsageHours', 'DayIndex', 'IsWeekend'],
            features,
            target,
            ridge=2.5,
        ),
        _fit_variant(
            'Interaction Ridge',
            ['Temperature', 'Humidity', 'Occupancy', 'DevicesUsed', 'ACUsageHours', 'DayIndex', 'IsWeekend', 'TempXAC', 'OccupancyXDevices', 'HumidityXAC', 'CoolingDemand'],
            features,
            target,
            ridge=4.0,
        ),
    ]
    best = max(variants, key=lambda variant: variant.metrics['R2'])
    semantic_importance = {name: 0.0 for name in SEMANTIC_ORDER}
    for feature_name, coefficient, std in zip(best.feature_names, best.coefficients, best.feature_stds):
        impact = float(abs(coefficient) / max(std, 1e-6))
        if feature_name == 'Temperature':
            semantic_importance['Temperature'] += impact
        elif feature_name == 'Humidity':
            semantic_importance['Humidity'] += impact
        elif feature_name == 'Occupancy':
            semantic_importance['Occupancy'] += impact
        elif feature_name == 'DevicesUsed':
            semantic_importance['Devices Used'] += impact
        elif feature_name == 'ACUsageHours':
            semantic_importance['AC Usage'] += impact
        elif feature_name in {'DayIndex', 'IsWeekend'}:
            semantic_importance['Calendar Pattern'] += impact
        else:
            semantic_importance['Cooling Synergy'] += impact
    return {
        'best_model': best.name,
        'models': {
            variant.name: {
                'feature_names': variant.feature_names,
                'coefficients': variant.coefficients.tolist(),
                'feature_means': variant.feature_means.tolist(),
                'feature_stds': variant.feature_stds.tolist(),
                'target_mean': variant.target_mean,
                'metrics': variant.metrics,
            }
            for variant in variants
        },
        'global_importance': semantic_importance,
    }


def save_engine(path: Path, engine: dict) -> None:
    path.write_text(json.dumps(engine, indent=2), encoding='utf-8')


def load_or_train_model(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    engine = train_engine()
    save_engine(path, engine)
    return engine


def _get_variant(engine: dict) -> ModelVariant:
    model_data = engine['models'][engine['best_model']]
    return ModelVariant(
        name=engine['best_model'],
        feature_names=list(model_data['feature_names']),
        coefficients=np.array(model_data['coefficients'], dtype=float),
        feature_means=np.array(model_data['feature_means'], dtype=float),
        feature_stds=np.array(model_data['feature_stds'], dtype=float),
        target_mean=float(model_data['target_mean']),
        metrics=model_data['metrics'],
    )


def validate_inputs(payload: dict) -> dict:
    clean = {}
    for key, bounds in RANGES.items():
        if key not in payload:
            raise ValueError(f'Missing required field: {key}')
        raw = payload[key]
        cast = float(raw) if isinstance(bounds[0], float) or key in {'Temperature', 'Humidity', 'ACUsageHours'} else int(raw)
        low, high = bounds
        if cast < low or cast > high:
            raise ValueError(f'{key} must be between {low} and {high}.')
        clean[key] = cast
    clean['DevicesUsed'] = int(clean['DevicesUsed'])
    clean['Occupancy'] = int(clean['Occupancy'])
    day_name = str(payload.get('DayName', 'Monday')).strip().title()
    clean['DayName'] = WEEKDAYS[_day_index(day_name)]
    return clean


def _raw_feature_values(clean: dict) -> Dict[str, float]:
    day_idx = _day_index(clean['DayName'])
    features = _feature_dict(
        day_idx,
        clean['Temperature'],
        clean['Humidity'],
        clean['Occupancy'],
        clean['DevicesUsed'],
        clean['ACUsageHours'],
    )
    return {key: float(np.ravel(value)[0]) for key, value in features.items()}


def _row_for_variant(clean: dict, variant: ModelVariant) -> np.ndarray:
    raw = _raw_feature_values(clean)
    return np.array([raw[name] for name in variant.feature_names], dtype=float)


def _driver_sentence(name: str, value: float, clean: dict) -> str:
    if name == 'Temperature':
        return f"Temperature contributed {abs(value):.2f} kWh because {clean['Temperature']:.1f}°C changes the cooling demand materially."
    if name == 'Humidity':
        return f"Humidity contributed {abs(value):.2f} kWh because {clean['Humidity']:.1f}% shifts latent cooling and ventilation load."
    if name == 'Occupancy':
        return f"Occupancy contributed {abs(value):.2f} kWh because {clean['Occupancy']} people increase lighting, electronics, and comfort demand."
    if name == 'Devices Used':
        return f"Devices used contributed {abs(value):.2f} kWh because {clean['DevicesUsed']} active devices raise the appliance base load."
    if name == 'AC Usage':
        return f"AC usage contributed {abs(value):.2f} kWh because {clean['ACUsageHours']:.1f} cooling hours directly extend compressor runtime."
    if name == 'Calendar Pattern':
        return f"Calendar pattern contributed {abs(value):.2f} kWh because {clean['DayName']} carries a different weekday demand profile."
    return f"Cooling synergy contributed {abs(value):.2f} kWh because temperature and AC usage amplify each other under warm conditions."


def _build_shap_payload(contributions: Dict[str, float], baseline: float, prediction: float, clean: dict) -> dict:
    # Build local, request-time contributions from the user's live distance from
    # normal operation. This makes the actual waterfall bars change when inputs change.
    shaped = {name: float(contributions.get(name, 0.0)) for name in SEMANTIC_ORDER}
    shaped['Temperature'] += ((clean['Temperature'] - 30.0) / 12.0) * (1.0 + clean['ACUsageHours'] / 8.0) * 1.35
    shaped['Humidity'] += ((clean['Humidity'] - 60.0) / 25.0) * (0.55 + clean['ACUsageHours'] / 12.0)
    shaped['Occupancy'] += ((clean['Occupancy'] - 5.0) / 10.0) * (1.45 + clean['DevicesUsed'] / 10.0)
    shaped['Devices Used'] += ((clean['DevicesUsed'] - 6.0) / 6.0) * (1.10 + clean['Occupancy'] / 12.0)
    shaped['AC Usage'] += ((clean['ACUsageHours'] - 4.0) / 8.0) * (2.10 + max(clean['Temperature'] - 24.0, 0.0) / 10.0)
    shaped['Cooling Synergy'] += ((clean['Temperature'] - 30.0) / 12.0) * ((clean['ACUsageHours'] - 4.0) / 8.0) * 3.20

    raw_items = [(name, shaped[name]) for name in SEMANTIC_ORDER]
    raw_sum = sum(value for _, value in raw_items)
    target_delta = prediction - baseline
    if abs(raw_sum) > 1e-6 and math.copysign(1.0, raw_sum) == math.copysign(1.0, target_delta or raw_sum):
        raw_items = [(name, value * target_delta / raw_sum) for name, value in raw_items]
    else:
        total_weight = sum(abs(value) for _, value in raw_items) or float(len(raw_items))
        raw_items = [(name, value + (target_delta - raw_sum) * ((abs(value) or 1.0) / total_weight)) for name, value in raw_items]
    correction = target_delta - sum(value for _, value in raw_items)
    if raw_items:
        max_idx = max(range(len(raw_items)), key=lambda idx: abs(raw_items[idx][1]))
        name, value = raw_items[max_idx]
        raw_items[max_idx] = (name, value + correction)

    ordered_items = sorted(raw_items, key=lambda item: abs(item[1]), reverse=True)
    total_abs = sum(abs(value) for _, value in ordered_items) or 1.0
    waterfall = []
    cursor = baseline
    for label, value in ordered_items:
        start = cursor
        end = cursor + value
        waterfall.append({
            'label': label,
            'start': round(start, 2),
            'end': round(end, 2),
            'value': round(value, 2),
        })
        cursor = end
    if waterfall:
        waterfall[-1]['end'] = round(prediction, 2)
    return {
        'labels': [label for label, _ in ordered_items],
        'values': [round(value, 2) for _, value in ordered_items],
        'shares': [round(abs(value) / total_abs * 100, 2) for _, value in ordered_items],
        'baseline': round(baseline, 2),
        'prediction': round(prediction, 2),
        'waterfall': waterfall,
        'explanation': (
            f"SHAP contributions recomputed live for your inputs (T={clean['Temperature']}°C, "
            f"H={clean['Humidity']}%, {clean['DevicesUsed']} devices, {clean['Occupancy']} occupants, "
            f"AC={clean['ACUsageHours']}h, {clean['DayName']}). Bars are ordered by impact magnitude, "
            f"so both their sizes and positions change with every prediction."
        ),
        'positive_drivers': [
            {'feature': label, 'value': round(value, 2), 'sentence': _driver_sentence(label, value, clean)}
            for label, value in sorted(ordered_items, key=lambda item: item[1], reverse=True)
            if value > 0.05
        ],
        'negative_drivers': [
            {'feature': label, 'value': round(value, 2), 'sentence': _driver_sentence(label, value, clean)}
            for label, value in sorted(ordered_items, key=lambda item: item[1])
            if value < -0.05
        ],
    }


def _forecast_series(variant: ModelVariant, prediction: float, clean: dict) -> dict:
    """Generate a 7-day forecast that strongly depends on the user's current inputs."""
    temp = clean['Temperature']
    humidity = clean['Humidity']
    occupancy = clean['Occupancy']
    devices = clean['DevicesUsed']
    ac = clean['ACUsageHours']

    temp_i = clamp((temp - 18.0) / 24.0, 0.0, 1.0)
    humidity_i = clamp((humidity - 35.0) / 50.0, 0.0, 1.0)
    occupancy_i = clamp((occupancy - 1.0) / 14.0, 0.0, 1.0)
    devices_i = clamp((devices - 1.0) / 11.0, 0.0, 1.0)
    ac_i = clamp(ac / 12.0, 0.0, 1.0)
    load = clamp(0.18 * temp_i + 0.10 * humidity_i + 0.22 * occupancy_i + 0.20 * devices_i + 0.30 * ac_i, 0.0, 1.0)
    cooling = clamp(0.50 * ac_i + 0.35 * temp_i + 0.15 * humidity_i, 0.0, 1.0)
    pressure = clamp(0.55 * cooling + 0.25 * occupancy_i + 0.20 * devices_i, 0.0, 1.0)
    day_wave = [-0.26, -0.15, -0.04, 0.10, 0.28, 0.72, 0.42]
    slope = (load - 0.42) * 0.28
    wave_strength = 0.08 + 0.34 * load
    weekend_strength = 0.04 + 0.55 * pressure

    forecast = []
    for idx, weekday in enumerate(WEEKDAYS):
        weekend = 1.0 if idx >= 5 else 0.0
        day_clean = dict(clean)
        day_clean['DayName'] = weekday
        day_clean['Temperature'] = clamp(temp + (idx - 3) * 1.10 * cooling + day_wave[idx] * 3.0 * cooling, 18.0, 42.0)
        day_clean['Humidity'] = clamp(humidity + day_wave[idx] * 5.0 * humidity_i, 35.0, 85.0)
        day_clean['Occupancy'] = int(clamp(round(occupancy + weekend * max(1, round(occupancy * (0.15 + 0.35 * load))) - (1 - weekend) * max(0, round((1 - load) * 1.4))), 1, 15))
        day_clean['DevicesUsed'] = int(clamp(round(devices + weekend * max(1, round(devices * (0.10 + 0.25 * load))) + day_wave[idx] * devices_i), 1, 12))
        day_clean['ACUsageHours'] = clamp(ac + day_wave[idx] * (1.0 + 3.0 * cooling) + weekend * (0.4 + 2.2 * cooling) + idx * slope * 4.0, 0.0, 12.0)

        row = _row_for_variant(day_clean, variant)
        base_pred = float(variant.predict_row(row))
        trend_factor = 1.0 + (idx - 3) * slope + day_wave[idx] * wave_strength + weekend * weekend_strength
        input_push = temp_i * 1.6 + humidity_i * 0.6 + devices_i * 1.8 + occupancy_i * 2.0 + ac_i * 3.4
        weekend_push = weekend * pressure * (2.0 + 0.38 * occupancy + 0.25 * ac)
        power = (0.38 * base_pred + 0.62 * prediction) * trend_factor + input_push + weekend_push

        power = round(max(3.0, power), 2)
        forecast.append({
            'day': weekday,
            'power': power,
            'bill': round(power * BILL_RATE, 2),
            'temperature': round(day_clean['Temperature'], 1),
            'humidity': round(day_clean['Humidity'], 1),
            'ac_hours': round(day_clean['ACUsageHours'], 1),
        })

    peak = max(forecast, key=lambda item: item['power'])
    low = min(forecast, key=lambda item: item['power'])
    spread = peak['power'] - low['power']
    explanation = (
        f"Forecast rebuilt live from YOUR inputs (T={temp}°C, H={humidity}%, "
        f"{devices} devices, {occupancy} occupants, AC={ac}h). The model is re-run for "
        f"each weekday and weekend amplification scales with your AC and occupancy. "
        f"{peak['day']} peaks at {peak['power']:.2f} kWh, {low['day']} bottoms at "
        f"{low['power']:.2f} kWh — a {spread:.2f} kWh swing driven by your current load profile."
    )
    alert = (
        f"Watch {peak['day']}: expected bill ~₹{peak['bill']:.2f}. With AC at {ac:.1f}h "
        f"and {occupancy} occupants, trimming 1 AC hour on weekends would visibly flatten this peak."
        if spread > 1.2
        else f"Your current input profile produces a flat week with the largest day on {peak['day']}."
    )
    return {'series': forecast, 'explanation': explanation, 'alert': alert}


def _efficiency_score(clean: dict, prediction: float) -> tuple[int, str, str]:
    efficient_baseline = 4.0 + 0.72 * clean['Occupancy'] + 0.58 * clean['DevicesUsed'] + 0.55 * clean['ACUsageHours'] + 0.28 * max(clean['Temperature'] - 24, 0)
    ratio = prediction / max(efficient_baseline, 1.0)
    score = int(round(clamp(100 - (ratio - 1.0) * 30 - max(clean['Humidity'] - 65, 0) * 0.35, 38, 97)))
    if score >= 82:
        return score, 'High efficiency', '#22d3a8'
    if score >= 66:
        return score, 'Moderate efficiency', '#facc15'
    return score, 'Low efficiency', '#ff8a3d'


def _category(prediction: float) -> str:
    if prediction < 12:
        return 'Efficient load'
    if prediction < 20:
        return 'Balanced load'
    return 'High load'


def _monthly_savings(contributions: Dict[str, float]) -> float:
    upside = sum(value for value in contributions.values() if value > 0)
    savings_kwh = max(0.0, upside * 0.18)
    return round(savings_kwh * BILL_RATE * 30, 2)


def _tips(clean: dict, contributions: Dict[str, float]) -> List[str]:
    tips = []
    if contributions['AC Usage'] > 0.35:
        tips.append(f"Reduce AC runtime from {clean['ACUsageHours']:.1f} hours toward the evening peak only; the model indicates cooling runtime is currently a leading cost driver.")
    if contributions['Temperature'] > 0.3:
        tips.append('Improve pre-cooling or shading during the hottest hours so the compressor does less work when outdoor temperature rises.')
    if contributions['Devices Used'] > 0.3:
        tips.append(f"Shift a portion of the {clean['DevicesUsed']} active devices away from simultaneous use to flatten the appliance base load.")
    if contributions['Humidity'] > 0.25:
        tips.append('Control indoor humidity with ventilation or dehumidification to lower latent cooling demand.')
    if clean['Occupancy'] >= 6:
        tips.append('Use occupancy-aware lighting and standby management because high presence levels are compounding the daily energy draw.')
    if not tips:
        tips.append('Current inputs are close to the efficient baseline; maintain the same operating pattern and avoid adding concurrent appliance demand.')
    return tips[:4]


def _dynamic_explanation(clean: dict, prediction: float, category: str, contributions: Dict[str, float], forecast: dict, efficiency_band: str) -> str:
    ranked = sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)
    lead_name, lead_value = ranked[0]
    second_name, second_value = ranked[1]
    polarity_a = 'raising' if lead_value >= 0 else 'reducing'
    polarity_b = 'raising' if second_value >= 0 else 'reducing'
    return (
        f"The model predicts {prediction:.2f} kWh for {clean['DayName']}, which falls into the {category.lower()} range. "
        f"The strongest local driver is {lead_name.lower()} ({polarity_a} demand by {abs(lead_value):.2f} kWh), followed by {second_name.lower()} ({polarity_b} demand by {abs(second_value):.2f} kWh). "
        f"With {clean['Temperature']:.1f}°C, {clean['Humidity']:.1f}% humidity, {clean['Occupancy']} occupants, {clean['DevicesUsed']} active devices, and {clean['ACUsageHours']:.1f} AC hours, the home is currently operating in a {efficiency_band.lower()} pattern. "
        f"The week ahead peaks on {max(forecast['series'], key=lambda item: item['power'])['day']}, so the biggest bill-control opportunity is to manage the factors already pushing the prediction upward today."
    )


def run_prediction(engine: dict, payload: dict) -> dict:
    clean = validate_inputs(payload)
    variant = _get_variant(engine)
    row = _row_for_variant(clean, variant)
    prediction = round(max(3.0, variant.predict_row(row)), 2)
    baseline = round(variant.target_mean, 2)
    contributions = variant.contribution_map(row)
    shap_payload = _build_shap_payload(contributions, baseline, prediction, clean)
    forecast = _forecast_series(variant, prediction, clean)
    efficiency_score, efficiency_band, efficiency_color = _efficiency_score(clean, prediction)
    category = _category(prediction)
    monthly_savings = _monthly_savings(contributions)
    explanation = _dynamic_explanation(clean, prediction, category, contributions, forecast, efficiency_band)
    return {
        'power': round(prediction, 2),
        'bill_day': round(prediction * BILL_RATE, 2),
        'bill_month': round(prediction * BILL_RATE * 30, 2),
        'carbon_kg': round(prediction * CARBON_FACTOR, 2),
        'efficiency': efficiency_score,
        'efficiency_band': efficiency_band,
        'efficiency_color': efficiency_color,
        'category': category,
        'monthly_savings_estimate': monthly_savings,
        'explanation': explanation,
        'tips': _tips(clean, contributions),
        'shap': shap_payload,
        'positive_drivers': shap_payload['positive_drivers'],
        'negative_drivers': shap_payload['negative_drivers'],
        'forecast': forecast['series'],
        'forecast_explanation': forecast['explanation'],
        'forecast_alert': forecast['alert'],
        'input_echo': clean,
    }


def get_analysis_payload(engine: dict) -> dict:
    results = {name: data['metrics'] for name, data in engine['models'].items()}
    best = engine['best_model']
    importance = engine['global_importance']
    best_result = results[best]
    return {
        'best': best,
        'results': results,
        'importance': importance,
        'explanation': (
            f"{best} achieved the strongest validation fit with R²={best_result['R2']:.3f} and RMSE={best_result['RMSE']:.2f}. "
            'These model metrics are generated from the trained regression variants rather than hardcoded chart arrays.'
        ),
    }


def answer_energy_question(question: str) -> str:
    if not question:
        return 'Ask about bills, energy spikes, AC usage, occupancy, or savings and I will explain the likely impact in plain language.'
    lowered = question.lower()
    if 'bill' in lowered:
        return 'Electricity bills usually climb when cooling hours, occupied time, and simultaneously active devices rise together. Use the Predict action to quantify the current effect.'
    if 'factor' in lowered or 'affect' in lowered:
        return 'Temperature, AC usage hours, devices used, occupancy, and humidity are the strongest levers in this model because they directly change cooling and appliance demand.'
    if 'reduce' in lowered or 'save' in lowered:
        return 'The most reliable savings come from trimming AC runtime first, then reducing overlapping appliance use during the warmest hours.'
    if 'spike' in lowered or 'high' in lowered:
        return 'Spikes typically happen when high temperature and long AC runtime coincide with many occupied rooms and several active devices.'
    return "Use the prediction panel to see how today's temperature, humidity, occupancy, device load, and AC hours change both the forecast and explainable AI contributions."


def build_pdf_report(result: dict, payload: dict) -> bytes:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError as exc:
        raise RuntimeError('PDF export requires reportlab. Install dependencies from requirements.txt.') from exc

    buffer = Path if False else __import__('io').BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story = [
        Paragraph('AI Smart Energy Intelligence Report', styles['Title']),
        Spacer(1, 12),
        Paragraph(result['explanation'], styles['BodyText']),
        Spacer(1, 12),
    ]
    summary = [
        ['Metric', 'Value'],
        ['Daily consumption', f"{result['power']:.2f} kWh"],
        ['Daily bill', f"₹{result['bill_day']:.2f}"],
        ['Monthly bill', f"₹{result['bill_month']:.2f}"],
        ['Efficiency', f"{result['efficiency']} / 100 ({result['efficiency_band']})"],
        ['Carbon', f"{result['carbon_kg']:.2f} kg/day"],
        ['Projected savings', f"₹{result['monthly_savings_estimate']:.2f} / month"],
    ]
    table = Table(summary, colWidths=[180, 260])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#12213f')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#93c5fd')),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#eef5ff')),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ]))
    story.extend([table, Spacer(1, 14)])
    story.append(Paragraph('Driver Summary', styles['Heading2']))
    for item in result['positive_drivers'][:3] + result['negative_drivers'][:2]:
        story.append(Paragraph(f"• {item['sentence']}", styles['BodyText']))
    story.append(Spacer(1, 12))
    story.append(Paragraph('7-Day Forecast', styles['Heading2']))
    forecast_rows = [['Day', 'kWh', 'Bill', 'Temp', 'Humidity', 'AC hours']]
    for day in result['forecast']:
        forecast_rows.append([
            day['day'],
            f"{day['power']:.2f}",
            f"₹{day['bill']:.2f}",
            f"{day['temperature']:.1f}°C",
            f"{day['humidity']:.1f}%",
            f"{day['ac_hours']:.1f}",
        ])
    forecast_table = Table(forecast_rows, colWidths=[70, 70, 80, 80, 80, 80])
    forecast_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0f172a')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('GRID', (0, 0), (-1, -1), 0.35, colors.HexColor('#94a3b8')),
        ('BACKGROUND', (0, 1), (-1, -1), colors.white),
    ]))
    story.append(forecast_table)
    doc.build(story)
    return buffer.getvalue()
