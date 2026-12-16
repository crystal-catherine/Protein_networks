import argparse
import os

from scipy import stats
import numpy as np
from sklearn.preprocessing import scale
from statsmodels.stats.multitest import multipletests
from scipy.stats import pearsonr
from tqdm import tqdm
from pyprocessmacro import Process
import pandas as pd
from utils import add_dummy_columns, dummy_code, regression_reduce_data, single_mediator
import statsmodels.api as sm
import re
import io
import sys


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='train')
    parser.add_argument('--loose', action='store_true', help='Use loose threshold for selecting proteins from training results')
    # parser.add_argument('--corrected', type=str, default='bonferroni')
    
    CONFIGs = parser.parse_args()

    output_folder = "../02_Protein_Mediation/prot_env-beha_new_loose" if CONFIGs.loose else "../02_Protein_Mediation/prot_env-beha_new"
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    print("1) loading data ...")
    results_folder = "../01_scca_env-beha/n_comp3_new_SES/"
    if CONFIGs.mode == 'train':
        # env_df = pd.read_csv("../1_sCCA_more/env-beha_n_comp-3/NNI_s0.3/train/Environmental_Comps.csv").dropna()
        # beha_df = pd.read_csv("../1_sCCA_more/env-beha_n_comp-3/NNI_s0.3/train/Psychiatric_Comps.csv").dropna()
        # env_beha_df = pd.merge(env_df, beha_df, on="eid")
        env_beha_df = pd.read_csv(os.path.join(results_folder, "Train_Comps.csv")).dropna()
    elif CONFIGs.mode == 'test':
        # env_df = pd.read_csv("../1_sCCA_more/env-beha_n_comp-3/NNI_s0.3/test/Environmental_Comps.csv").dropna()
        # beha_df = pd.read_csv("../1_sCCA_more/env-beha_n_comp-3/NNI_s0.3/test/Psychiatric_Comps.csv").dropna()
        # env_beha_df = pd.merge(env_df, beha_df, on="eid")
        env_beha_df = pd.read_csv(os.path.join(results_folder, "Test_Comps.csv")).dropna()
    elif CONFIGs.mode == 'all':
        env_beha_df_train = pd.read_csv(os.path.join(results_folder, "Train_Comps.csv")).dropna()
        env_beha_df_test = pd.read_csv(os.path.join(results_folder, "Test_Comps.csv")).dropna()
        env_beha_df = pd.concat([env_beha_df_train, env_beha_df_test], axis=0).reset_index(drop=True)
    else:
        env_df = pd.read_csv(os.path.join(results_folder, "Environmental_Comps.csv")).dropna()
        beha_df = pd.read_csv(os.path.join(results_folder, "Psychiatric_Comps.csv")).dropna()
        env_beha_df = pd.merge(env_df, beha_df, on="eid")
        # env_beha_df = pd.read_csv("../1_sCCA/env-beha_n_comp-3/NI_s0.3/Train_Comps.csv").dropna()

    # if CONFIGs.mode == 'ni':
    #     prot_df = pd.read_csv("../0_dataset/new_split/NI/NI_protein0.csv").dropna()
    # else:
    #     prot_df = pd.read_csv("../0_dataset/new_split/NNI/NNI_protein0.csv").dropna().iloc[:, 1:]

    if CONFIGs.mode == 'ni':
        prot_df = pd.read_csv("../0_dataset_All/protein_index2.csv")
    else:
        prot_df = pd.read_csv("../0_dataset_All/protein_index0.csv")
    prot_df = prot_df.fillna(prot_df.median(numeric_only=True)).dropna(axis=1, how='any')
        
    pdcovariates = pd.read_excel("../0_dataset_All/covariants_prot_plate.xlsx").dropna()
    df_merged = env_beha_df.merge(prot_df, on="eid").merge(pdcovariates, on="eid")
    
    prot_columns = [col for col in prot_df.columns if col != "eid"]
    
    print("2) encoding covariates ...")
    covariates = np.column_stack((dummy_code(np.array(df_merged.Sex), iscontinous=False, demean=True), dummy_code(np.array(df_merged.Age), iscontinous=True, demean=True)))
    covariates = np.column_stack((covariates, dummy_code(np.array(df_merged.BMI), iscontinous=True, demean=True)))
    covariates = np.column_stack((covariates, dummy_code(np.array(df_merged.Plate), iscontinous=False, demean=True)))
    # # Create the encoded covariate columns and add them to the DataFrame
    base_covars = []
    df_merged, base_covars = add_dummy_columns(df_merged, df_merged.Sex, 'Sex', False, base_covars)
    df_merged, base_covars = add_dummy_columns(df_merged, df_merged.Age, 'Age', True, base_covars)
    # df_merged, prot_covars = add_dummy_columns(df_merged, df_merged.BMI, 'BMI', True, base_covars)
    # df_merged, covariate_cols = add_dummy_columns(df_merged, df_merged.Plate, 'Plate', False, covariate_cols)

    print("3) regressing residual data ...")
    df_merged[prot_columns] = regression_reduce_data(scale(np.array(df_merged[prot_columns])), covariates)
    print("Number of subjects:", df_merged.shape[0])
    pdbehav = pd.read_csv("../0_dataset_All/mental_health_2.csv")
    pdbehav = pdbehav.drop(columns=['Seen a doctor (GP)', 'Seen a psychiatrist'])
    pdbehav = pdbehav.fillna(pdbehav.median(numeric_only=True))
    pdbehav = pdbehav[pdbehav['eid'].isin(df_merged['eid'])]
    # plot_covariates_behaviors(df_merged, pdbehav, '0_info/prot-med_env-beha/')

    print("4) scaling data ...")
    columns = [col for col in df_merged.columns if col != "eid"]
    df_merged[columns] = scale(np.array(df_merged[columns]))

    # # "Histogram"
    # # all_protein_values = df_merged[prot_columns].values.flatten()
    # # clipped_values = np.clip(all_protein_values, -10, 10)

    # # plt.figure(figsize=(8, 5))
    # # plt.hist(clipped_values, bins=50, edgecolor='black', alpha=0.7, density=True)
    # # plt.xlabel('Standardized Protein Expression')
    # # plt.ylabel('Density')
    # # plt.title('Histogram of All Standardized Protein Data (-10 to 10)')
    # # plt.xlim(-10, 10)
    # # plt.grid(axis='y', alpha=0.75)

    # # plt.savefig('protein_histogram_clipped.png', dpi=300, bbox_inches='tight')
    # # plt.close()

    # # "Correlation heatmap"
    # # # Compute the correlation matrix using only the protein columns
    # # correlation_matrix = df_merged[prot_columns].corr()
    # # correlation_matrix.to_csv('protein_correlation_matrix.csv')

    # # # Plot the correlation heatmap
    # # plt.figure(figsize=(12, 10))
    # # sns.heatmap(correlation_matrix, cmap="coolwarm", annot=False, center=0, mask=np.abs(correlation_matrix) < 0.9, )

    # # # Set the title
    # # plt.title("Protein Correlation Map")

    # # # Save the figure
    # # plt.savefig('protein_correlation_map_masked.png', dpi=300, bbox_inches='tight')
    # # plt.close()

    # prot_beha_assoc = {}

    print("5) mediation analysis ...")
    for i in range(3):

        # filtering proteins based on training results (if in test mode)
        if CONFIGs.mode == 'test':
            results_folder = output_folder.replace('_loose', '') if CONFIGs.loose else output_folder
            train_env_prot_effect = pd.read_excel(f'{results_folder}/train/mediation_results_Comp-{i+1}.xlsx', sheet_name='Prot_Beha')
            train_prot_beha_effect = pd.read_excel(f'{results_folder}/train/mediation_results_Comp-{i+1}.xlsx', sheet_name='Env_Prot')
            train_indirect_effect = pd.read_excel(f'{results_folder}/train/mediation_results_Comp-{i+1}.xlsx', sheet_name='Effect_indirect')

            prot_columns_1 = train_env_prot_effect[train_env_prot_effect["p_fdr_bh"] < 0.05]['M'].to_list()
            prot_columns_2 = train_prot_beha_effect[train_prot_beha_effect["p_fdr_bh"] < 0.05]['M'].to_list()
            prot_columns_3 = train_indirect_effect[train_indirect_effect["p_fdr_bh"] < 0.05]['M'].to_list() if CONFIGs.loose == False else train_indirect_effect[train_indirect_effect["p"] < 0.05]['M'].to_list()

            prot_columns = list(set(prot_columns_3) & set(prot_df.columns))

        beha_col = f'Behavioral [Comp {i+1}]'
        env_col = f'Environmental [Comp {i+1}]'
        covar_cols = base_covars  # Age + Sex

        all_results_beha = []
        all_results_prot = []
        all_results_direct = []
        all_results_indirect = []

        env_comp = 'Environmental [Comp %d]' % (i + 1)
        # beha_comp = 'Psychiatric [Comp %d]' % (i + 1)
        beha_comp = 'Behavioral [Comp %d]' % (i + 1)


        if i == 0:
            df_merged[env_comp] = df_merged[env_comp] * -1
            df_merged[beha_comp] = df_merged[beha_comp] * -1

        all_results = []
        for j in tqdm(range(0, len(prot_columns))):
            med = prot_columns[j]
            """Corresponding mediation model:
            Environment --> Protein --> Behavior
            Protein ~ Environment + covariates (age, sex, BMI, plate)
            Behavior ~ Protein + covariates (age, sex)"""
            p, inspect_rep, direct_rep, env_prot_rep, prot_beha_rep, indirect_rep = single_mediator(data=df_merged,
                                                                                                    x=env_comp,
                                                                                                    m=med,
                                                                                                    m_covariates=None,
                                                                                                    y_covariates=base_covars,  # Add the covariate argument
                                                                                                    y=beha_comp,
                                                                                                    n_boot=5000,
                                                                                                    n_jobs=48)
            
            print(f"All Report:\n")
            print(inspect_rep)
            all_results_direct.append(direct_rep)
            # indirect_rep['Name'] = med
            all_results_prot.append(env_prot_rep)
            all_results_beha.append(prot_beha_rep)

            all_results_indirect.append(indirect_rep)
        

        df_beha = pd.concat(all_results_beha, ignore_index=False)
        df_prot = pd.concat(all_results_prot, ignore_index=False)
        df_direct = pd.concat(all_results_direct, ignore_index=False)
        df_indirect = pd.concat(all_results_indirect, ignore_index=False)

        df_beha["p_bonferroni"] = multipletests(df_beha["p"], method='bonferroni')[1]
        df_prot["p_bonferroni"] = multipletests(df_prot["p"], method='bonferroni')[1]
        df_direct["p_bonferroni"] = multipletests(df_direct["p"], method='bonferroni')[1]
        df_indirect["p_bonferroni"] = multipletests(df_indirect["p"], method='bonferroni')[1]

        df_beha["p_fdr_bh"] = multipletests(df_beha["p"], method='fdr_bh')[1]
        df_prot["p_fdr_bh"] = multipletests(df_prot["p"], method='fdr_bh')[1]
        df_direct["p_fdr_bh"] = multipletests(df_direct["p"], method='fdr_bh')[1]
        df_indirect["p_fdr_bh"] = multipletests(df_indirect["p"], method='fdr_bh')[1]
        
        folder = os.path.join(output_folder, CONFIGs.mode)
        if not os.path.exists(folder):
            os.makedirs(folder)

        with pd.ExcelWriter(f"{folder}/mediation_results_Comp-{i+1}.xlsx") as writer:  # _{CONFIGs.corrected}
            df_beha.to_excel(writer, sheet_name="Prot_Beha", index=True)
            df_prot.to_excel(writer, sheet_name="Env_Prot", index=True)
            df_direct.to_excel(writer, sheet_name="Effect_direct", index=True)
            df_indirect.to_excel(writer, sheet_name="Effect_indirect", index=False)
    
    print("All results saved to csvs!")