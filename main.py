from model import generate_demo_data, train_model
df = generate_demo_data()
model, train, test, y_true, y_pred, metrics = train_model(df)

mae = metrics['MAE']
mape = metrics['MAPE']
rmse = metrics['RMSE']

print(f"MAE: {mae:.2f}")
print(f"MAPE: {mape:.2f}%")
print(f"RMSE: {rmse:.2f}")