import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def importance_bars(final_importance_summary, savepath=""):
    sns.set_theme(style="whitegrid")
    plt.rcParams['font.size'] = 9

    # Sort the summary dataframe for plotting (highest importance at the top)
    plot_df = final_importance_summary.reset_index().sort_values(by='Mean_Importance_Drop', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    # Create horizontal bar plot with standard deviation error bars
    ax.barh(
        plot_df['Variable / Block'], 
        plot_df['Mean_Importance_Drop'], 
        xerr=plot_df['Std_Importance_Drop'],
        color='#1f77b4', 
        edgecolor='none', 
        alpha=0.85,
        error_kw={'ecolor': '#444444', 'lw': 1.5, 'capsize': 2}
    )

    # Axis formatting
    ax.set_xlabel('Mean Drop in Concordance Index (on test data)', fontweight='bold', labelpad=8)
    ax.set_ylabel('Features', fontweight='bold', labelpad=8)
    ax.set_title('Permutation Feature Importance Across Folds & Imputations', fontweight='bold', fontsize=13, pad=15)

    # Clean up layout margins
    sns.despine(left=True, bottom=True)
    plt.tight_layout()

    # Save figure
    plt.savefig(Path(savepath, "feature_importance_pooled.png"), bbox_inches='tight')
    plt.show()



