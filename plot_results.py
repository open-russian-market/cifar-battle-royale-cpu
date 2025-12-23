import matplotlib.pyplot as plt
import numpy as np

# Data from your benchmark results
methods_data = {
    # Boosting methods (red with different shapes)
    'XGBoost': {'time': 571.65, 'accuracy': 53.89, 'color': 'red', 'marker': 'o'},
    'LightGBM': {'time': 267.34, 'accuracy': 53.11, 'color': 'red', 'marker': 's'},
    # 'CatBoost': {'time': 5606.46, 'accuracy': 56.73, 'color': 'red', 'marker': '^'},

    # Random Forest (orange with different shapes)
    'Random Forest': {'time': 43.23, 'accuracy': 46.46, 'color': 'orange', 'marker': 'o'},

    # CNN methods (yellow with different shapes)
    'PyTorch CNN': {'time': 74.94, 'accuracy': 66.00, 'color': 'yellow', 'marker': 'o'},
    'Keras CNN': {'time': 40.04, 'accuracy': 67.81, 'color': 'yellow', 'marker': 's'},

    # Linear methods (black with different shapes)
    # 'Linear SVM': {'time': 3849.76, 'accuracy': 37.57, 'color': 'black', 'marker': 'o'},
    'Logistic Regression': {'time': 15.38, 'accuracy': 40.51, 'color': 'black', 'marker': 's'},
    'PyTorch Linear': {'time': 7.78, 'accuracy': 36.22, 'color': 'black', 'marker': '^'},
    'Keras Linear': {'time': 8.10, 'accuracy': 38.38, 'color': 'black', 'marker': 'v'},

    # MLP methods (grey with different shapes)
    'PyTorch MLP': {'time': 21.42, 'accuracy': 46.52, 'color': 'grey', 'marker': 'o'},
    'Keras MLP': {'time': 18.40, 'accuracy': 44.44, 'color': 'grey', 'marker': 's'},

    # LSTM methods (purple with different shapes)
    'PyTorch LSTM': {'time': 80.45, 'accuracy': 54.18, 'color': 'purple', 'marker': 'o'},
    'Keras LSTM': {'time': 94.53, 'accuracy': 57.33, 'color': 'purple', 'marker': 's'},
}

def create_performance_plot():
    """Create scatter plot of test accuracy vs training time for different ML methods."""

    plt.figure(figsize=(12, 8))

    # Plot each method
    for method_name, data in methods_data.items():
        plt.scatter(data['time'], data['accuracy'],
                   c=data['color'], marker=data['marker'],
                   s=100, alpha=0.8, edgecolors='black', linewidth=1,
                   label=method_name)

    # Customize the plot
    plt.xlabel('Training Time (seconds)', fontsize=12)
    plt.ylabel('Test Accuracy (%)', fontsize=12)
    plt.title('CIFAR-10 Classification: Accuracy vs Training Time', fontsize=14, fontweight='bold')

    # Add grid
    plt.grid(True, alpha=0.3)

    # Add legend
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)

    # Set axis limits with some padding
    plt.xlim(0, max([data['time'] for data in methods_data.values()]) * 1.1)
    plt.ylim(30, 75)

    plt.tight_layout()
    plt.savefig('cifar_battle_royale_results.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'cifar_battle_royale_results.png'")

    # Show some statistics
    print("\nPerformance Summary:")
    print("=" * 50)

    # Best accuracy
    best_acc = max([data['accuracy'] for data in methods_data.values()])
    best_methods = [name for name, data in methods_data.items() if data['accuracy'] == best_acc]
    print(f"Best accuracy: {best_acc:.2f}% ({', '.join(best_methods)})")

    # Fastest training
    fastest_time = min([data['time'] for data in methods_data.values()])
    fastest_methods = [name for name, data in methods_data.items() if data['time'] == fastest_time]
    print(f"Fastest training: {fastest_time:.2f}s ({', '.join(fastest_methods)})")

    # Best accuracy under 60 seconds
    fast_methods = {name: data for name, data in methods_data.items() if data['time'] < 60}
    if fast_methods:
        best_fast_acc = max([data['accuracy'] for data in fast_methods.values()])
        best_fast_methods = [name for name, data in fast_methods.items() if data['accuracy'] == best_fast_acc]
        print(f"Best accuracy under 60s: {best_fast_acc:.2f}% ({', '.join(best_fast_methods)})")

if __name__ == '__main__':
    create_performance_plot()