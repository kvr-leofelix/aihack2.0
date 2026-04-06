#!/usr/bin/env python3
"""
COMPREHENSIVE LOAN DEFAULT PREDICTION SYSTEM
=============================================

Single unified entry point for:
1. Model Training
2. Feature Processing
3. Default Prediction
4. Output Generation

Usage:
    python main.py --train              (Train model)
    python main.py --predict            (Make predictions)
    python main.py --full               (Full pipeline)
    python main.py --setup              (Initialize folders)

Author: AI Model
Date: November 2025
"""

import os
import sys
import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# ================================================================================
# PROJECT CONFIGURATION
# ================================================================================

class Config:
    """Project configuration and paths"""

    # Folders
    DATA_DIR = "data"
    TRAINING_DIR = os.path.join(DATA_DIR, "training")
    TEST_DIR = os.path.join(DATA_DIR, "test")
    OUTPUT_DIR = os.path.join(DATA_DIR, "output")
    MODELS_DIR = "models"

    # Files
    TRAIN_DATA = os.path.join(TRAINING_DIR, "train_data.csv")
    TEST_DATA = os.path.join(TEST_DIR, "applicants_for_prediction.csv")
    PREDICTIONS_OUTPUT = os.path.join(OUTPUT_DIR, "loan_default_predictions.csv")
    FEATURE_IMPORTANCE = os.path.join(OUTPUT_DIR, "feature_importance.csv")
    MODEL_PERFORMANCE = os.path.join(OUTPUT_DIR, "model_performance.csv")
    MODEL_FILE = os.path.join(MODELS_DIR, "trained_model.pkl")
    SCALER_FILE = os.path.join(MODELS_DIR, "feature_scaler.pkl")

    # Features (ALL 23)
    FEATURES = [
        'Major_Media_Code', 'Internet_Details', 'Reception_Type_Category',
        'Gender', 'Single_Married_Status', 'Number_of_Dependents', 'Age',
        'Residence_Type', 'Name_Type', 'Rent_Burden_Amount',
        'Duration_of_Residence_Months', 'Family_Composition_Type',
        'Living_Arrangement_Type', 'Insurance_Job_Type', 'Employment_Type',
        'Employment_Status_Type', 'Industry_Type', 'Company_Size_Category',
        'Duration_of_Employment_Months', 'Total_Annual_Income',
        'Number_of_Unsecured_Loans', 'Amount_of_Unsecured_Loans',
        'Application_Limit_Amount'
    ]

# ================================================================================
# UTILITY FUNCTIONS
# ================================================================================

def setup_folders():
    """Create project folder structure"""
    folders = [
        Config.TRAINING_DIR,
        Config.TEST_DIR,
        Config.OUTPUT_DIR,
        Config.MODELS_DIR
    ]

    print("\n[SETUP] Creating project folders...")
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        print(f"  ✓ {folder}/")

    print("[✓] Folders created successfully!\n")

def generate_training_data(n_samples=1000):
    """Generate sample training data with all 23 features"""
    np.random.seed(42)

    print("[TRAINING] Generating sample training data...")

    data = {
        'Major_Media_Code': np.random.choice([1, 2, 3, 5, 6, 7, 8, 9, 11, 99], n_samples, 
                                            p=[0.15, 0.05, 0.08, 0.05, 0.10, 0.08, 0.05, 0.05, 0.35, 0.04]),
        'Internet_Details': np.random.choice([0, 1, 2, 3, 4, 99], n_samples, 
                                            p=[0.30, 0.25, 0.15, 0.10, 0.18, 0.02]),
        'Reception_Type_Category': np.random.choice([0, 1, 101, 300, 502, 1701, 1801], n_samples, 
                                                   p=[0.15, 0.10, 0.05, 0.03, 0.15, 0.25, 0.27]),
        'Gender': np.random.choice([1, 2], n_samples),
        'Single_Married_Status': np.random.choice([1, 2], n_samples, p=[0.40, 0.60]),
        'Number_of_Dependents': np.random.choice([0, 1, 2, 3, 4], n_samples, p=[0.35, 0.25, 0.20, 0.15, 0.05]),
        'Age': np.random.randint(22, 65, n_samples),
        'Residence_Type': np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9], n_samples, 
                                          p=[0.15, 0.20, 0.05, 0.15, 0.15, 0.05, 0.03, 0.10, 0.12]),
        'Name_Type': np.random.choice([1, 2, 3], n_samples, p=[0.50, 0.30, 0.20]),
        'Rent_Burden_Amount': np.random.randint(0, 150000, n_samples),
        'Duration_of_Residence_Months': np.random.randint(1, 360, n_samples),
        'Family_Composition_Type': np.random.choice([1, 2, 3, 4, 5, 6], n_samples, 
                                                    p=[0.15, 0.25, 0.15, 0.20, 0.15, 0.10]),
        'Living_Arrangement_Type': np.random.choice([1, 2, 3], n_samples, p=[0.75, 0.15, 0.10]),
        'Insurance_Job_Type': np.random.choice([1, 2, 3, 4], n_samples, p=[0.70, 0.10, 0.10, 0.10]),
        'Employment_Type': np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.05, 0.70, 0.10, 0.08, 0.07]),
        'Employment_Status_Type': np.random.choice([1, 2, 3], n_samples, p=[0.85, 0.10, 0.05]),
        'Industry_Type': np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 99], n_samples,
                                         p=[0.15, 0.08, 0.03, 0.05, 0.12, 0.04, 0.08, 0.10, 0.05, 0.02, 0.02, 0.02, 0.03, 0.02, 0.06, 0.04, 0.03, 0.01, 0.01, 0.04]),
        'Company_Size_Category': np.random.choice([1, 2, 3, 4, 5, 6, 7, 8, 9], n_samples, 
                                                 p=[0.05, 0.15, 0.20, 0.15, 0.12, 0.10, 0.10, 0.08, 0.05]),
        'Duration_of_Employment_Months': np.random.randint(1, 480, n_samples),
        'Total_Annual_Income': np.random.randint(2000000, 12000000, n_samples),
        'Number_of_Unsecured_Loans': np.random.choice([0, 1, 2, 3, 4], n_samples, 
                                                      p=[0.50, 0.25, 0.15, 0.07, 0.03]),
        'Amount_of_Unsecured_Loans': np.random.randint(0, 3000000, n_samples),
        'Application_Limit_Amount': np.random.randint(100000, 5000000, n_samples),
    }

    df = pd.DataFrame(data)

    # Generate target (1 = Default/Rejected, 0 = No Default/Approved)
    loan_status = []
    for idx in range(len(df)):
        score = 0
        row = df.iloc[idx]

        if row['Total_Annual_Income'] > 10000000: score += 35
        elif row['Total_Annual_Income'] > 7000000: score += 25
        elif row['Total_Annual_Income'] > 5000000: score += 15
        elif row['Total_Annual_Income'] > 3000000: score += 5
        else: score -= 10

        if row['Number_of_Unsecured_Loans'] == 0: score += 20
        elif row['Number_of_Unsecured_Loans'] == 1: score += 10
        elif row['Number_of_Unsecured_Loans'] >= 3: score -= 15

        ratio = row['Application_Limit_Amount'] / row['Total_Annual_Income']
        if ratio < 0.3: score += 15
        elif ratio < 0.5: score += 8
        elif ratio > 0.7: score -= 10

        if row['Duration_of_Employment_Months'] > 120: score += 15
        elif row['Duration_of_Employment_Months'] > 60: score += 10
        elif row['Duration_of_Employment_Months'] > 24: score += 5
        else: score -= 5

        if row['Employment_Type'] == 2: score += 8
        if row['Company_Size_Category'] <= 3: score += 10
        if row['Residence_Type'] in [1, 8]: score += 15
        if row['Duration_of_Residence_Months'] > 120: score += 10
        if 30 <= row['Age'] <= 55: score += 10
        if row['Single_Married_Status'] == 2: score += 8
        if row['Employment_Status_Type'] == 1: score += 10
        if row['Insurance_Job_Type'] == 1: score += 8

        score += np.random.randint(-8, 8)
        loan_status.append(1 if score < 70 else 0)

    df['Default'] = loan_status
    df.to_csv(Config.TRAIN_DATA, index=False)

    print(f"  ✓ Generated {n_samples} training samples")
    return df

# ================================================================================
# MODEL TRAINING
# ================================================================================

def train_model():
    """Train the loan default prediction model"""

    print("\n" + "="*100)
    print("PHASE 1: MODEL TRAINING")
    print("="*100)

    # Generate training data
    df = generate_training_data(n_samples=1000)

    # Prepare features
    print("\n[TRAINING] Preparing features...")
    X = df[Config.FEATURES]
    y = df['Default']

    # Split data
    print("[TRAINING] Splitting data (80% train, 20% validation)...")
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Scale features
    print("[TRAINING] Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    # Train model
    print("[TRAINING] Training Logistic Regression model...")
    model = LogisticRegression(random_state=42, max_iter=2000, class_weight='balanced', solver='lbfgs')
    model.fit(X_train_scaled, y_train)

    # Evaluate
    print("\n[TRAINING] Evaluating model...")
    train_acc = accuracy_score(y_train, model.predict(X_train_scaled))
    val_acc = accuracy_score(y_val, model.predict(X_val_scaled))
    val_auc = roc_auc_score(y_val, model.predict_proba(X_val_scaled)[:, 1])

    print(f"  Training Accuracy:   {train_acc*100:.2f}%")
    print(f"  Validation Accuracy: {val_acc*100:.2f}%")
    print(f"  AUC-ROC Score:       {val_auc:.4f}")

    # Save model and scaler
    print("\n[TRAINING] Saving model and scaler...")
    with open(Config.MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    with open(Config.SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)

    print(f"  ✓ Model saved to: {Config.MODEL_FILE}")
    print(f"  ✓ Scaler saved to: {Config.SCALER_FILE}")

    # Save feature importance
    print("\n[TRAINING] Calculating feature importance...")
    importance_df = pd.DataFrame({
        'Feature': Config.FEATURES,
        'Coefficient': model.coef_[0],
        'Abs_Coefficient': np.abs(model.coef_[0])
    }).sort_values('Abs_Coefficient', ascending=False)

    importance_df.to_csv(Config.FEATURE_IMPORTANCE, index=False)
    print(f"  ✓ Feature importance saved to: {Config.FEATURE_IMPORTANCE}")

    print("\n" + "="*100)
    print("TRAINING COMPLETE!")
    print("="*100)

    return model, scaler

# ================================================================================
# MODEL PREDICTION
# ================================================================================

def predict_defaults():
    """Make predictions from test data"""

    print("\n" + "="*100)
    print("PHASE 2: MAKING PREDICTIONS")
    print("="*100)

    # Load model and scaler
    print("\n[PREDICTION] Loading trained model...")
    with open(Config.MODEL_FILE, 'rb') as f:
        model = pickle.load(f)
    with open(Config.SCALER_FILE, 'rb') as f:
        scaler = pickle.load(f)
    print("  ✓ Model loaded")

    # Load test data
    print("\n[PREDICTION] Loading test data...")
    try:
        test_df = pd.read_csv(Config.TEST_DATA)
        print(f"  ✓ Loaded {len(test_df)} applicants")
    except FileNotFoundError:
        print(f"  ✗ ERROR: Test file not found: {Config.TEST_DATA}")
        return None

    # Check for ID column
    print("\n[PREDICTION] Checking for ID column...")
    id_column = None
    for col in ['ID', 'Id', 'id', 'Application_ID', 'Applicant_ID', 'Customer_ID']:
        if col in test_df.columns:
            id_column = col
            print(f"  ✓ Found ID column: '{id_column}'")
            break

    if id_column is None:
        print("  → Creating sequential IDs...")
        test_df['ID'] = range(1, len(test_df) + 1)
        id_column = 'ID'

    # Validate features
    print("\n[PREDICTION] Validating features...")
    missing_features = set(Config.FEATURES) - set(test_df.columns)

    if missing_features:
        print(f"  ✗ ERROR: Missing {len(missing_features)} features!")
        for feat in sorted(missing_features):
            print(f"    - {feat}")
        return None

    print(f"  ✓ All 23 features present")

    # Make predictions
    print("\n[PREDICTION] Making predictions...")
    X_test = test_df[Config.FEATURES]
    X_test_scaled = scaler.transform(X_test)

    probabilities = model.predict_proba(X_test_scaled)
    predictions = model.predict(X_test_scaled)

    print(f"  ✓ Predictions generated for {len(test_df)} applicants")

    # Create results
    print("\n[PREDICTION] Creating results...")
    results_df = pd.DataFrame({
        'ID': test_df[id_column],
        'Default_Probability_Percentage': probabilities[:, 1] * 100,
        'Approval_Probability_Percentage': probabilities[:, 0] * 100,
        'Prediction_Status': ['Defaulter (High Risk)' if p == 1 else 'Non-Defaulter (Approved)' for p in predictions],
        'Risk_Category': pd.cut(probabilities[:, 1] * 100, 
                               bins=[0, 20, 40, 60, 80, 100],
                               labels=['Very Low Risk', 'Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']),
        'Confidence_Score': np.max(probabilities, axis=1) * 100
    })

    results_df = results_df.sort_values('Default_Probability_Percentage', ascending=False)
    results_df.to_csv(Config.PREDICTIONS_OUTPUT, index=False)

    print(f"  ✓ Predictions saved to: {Config.PREDICTIONS_OUTPUT}")

    # Summary statistics
    print("\n[PREDICTION] SUMMARY STATISTICS:")
    print("-"*100)
    print(f"  Total Applicants: {len(results_df)}")
    print(f"  High Risk Defaulters: {(predictions == 1).sum()} ({(predictions == 1).sum()/len(predictions)*100:.1f}%)")
    print(f"  Low Risk (Approved): {(predictions == 0).sum()} ({(predictions == 0).sum()/len(predictions)*100:.1f}%)")
    print()
    print(f"  Average Default Probability: {results_df['Default_Probability_Percentage'].mean():.2f}%")
    print(f"  Maximum Default Probability: {results_df['Default_Probability_Percentage'].max():.2f}%")
    print(f"  Minimum Default Probability: {results_df['Default_Probability_Percentage'].min():.2f}%")

    print("\n" + "="*100)
    print("PREDICTION COMPLETE!")
    print("="*100)

    return results_df

# ================================================================================
# MAIN EXECUTION
# ================================================================================

def main():
    """Main execution function"""

    parser = argparse.ArgumentParser(description='Loan Default Prediction System')
    parser.add_argument('--setup', action='store_true', help='Setup project folders')
    parser.add_argument('--train', action='store_true', help='Train model only')
    parser.add_argument('--predict', action='store_true', help='Make predictions only')
    parser.add_argument('--full', action='store_true', help='Full pipeline (train + predict)')

    args = parser.parse_args()

    # Default to full if no args
    if not any([args.setup, args.train, args.predict, args.full]):
        args.full = True

    print("\n" + "█"*100)
    print("█  COMPREHENSIVE LOAN DEFAULT PREDICTION SYSTEM")
    print("█"*100 + "\n")

    if args.setup or args.full:
        setup_folders()

    if args.train or args.full:
        train_model()

    if args.predict or args.full:
        if args.full:
            # Already trained, now predict
            predict_defaults()
        elif not os.path.exists(Config.MODEL_FILE):
            print("[✗] ERROR: Model not found. Please train first: python main.py --train")
        else:
            predict_defaults()

    print("\n" + "█"*100)
    print("█  ALL OPERATIONS COMPLETED!")
    print("█"*100 + "\n")

if __name__ == "__main__":
    main()
