#!/usr/bin/env python

import argparse
import csv
import os
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sparsemodels.functions import sgcca_rwrapper, parallel_sgcca, fdrcorrection, plot_parameter_selection, stack_ones, plot_scatter_histogram, plot_ncomponents
from sparsemodels.functions import pickle_save_model, pickle_load_model
from sparsemodels.cynumstats import cy_lin_lstsqr_mat
from scipy.stats import pearsonr
import statsmodels.api as sm
from statsmodels.formula.api import ols
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from utils import plot_covariates_behaviors

def normalize_ordinals(X):
	X_norm = X.copy()
	ordinal_4 = ['Depressed mood', 'Unenthusiasm', 'Tenseness', 'Tiredness']
	X_norm[ordinal_4] = X_norm[ordinal_4] / 3.0
	ordinal_3 = ['Smoke', 'Alcohol status']
	X_norm[ordinal_3] = X_norm[ordinal_3] / 2.0
	return(X_norm)

def remove_correlated_bymissingness(df, threshold=0.9, method='missing'):
	"""
	Remove correlated variables, keeping the "best" one.
	
	Parameters:
	-----------
	method : str
		'variance' - keep variable with higher variance
		'missing' - keep variable with less missing data
		'first' - keep first variable encountered (default behavior)
	"""
	corr_matrix = df.corr().abs()
	
	# Variables to remove
	to_drop = set()

	# Iterate through correlation matrix
	for i in range(len(corr_matrix.columns)):
		for j in range(i+1, len(corr_matrix.columns)):
			if corr_matrix.iloc[i, j] > threshold:
				var1 = corr_matrix.columns[i]
				var2 = corr_matrix.columns[j]
				
				# Skip if one already marked for removal
				if var1 in to_drop or var2 in to_drop:
					continue
				
				# Decide which to keep
				if method == 'variance':
					if df[var1].var() >= df[var2].var():
						to_drop.add(var2)
						print(f"Dropping {var2} (corr={corr_matrix.iloc[i,j]:.3f}, "
							  f"keeping {var1} with higher variance)")
					else:
						to_drop.add(var1)
						print(f"Dropping {var1} (corr={corr_matrix.iloc[i,j]:.3f}, "
							  f"keeping {var2} with higher variance)")
				
				elif method == 'missing':
					if df[var1].isnull().sum() <= df[var2].isnull().sum():
						to_drop.add(var2)
					else:
						to_drop.add(var1)
				
				else:  # 'first'
					to_drop.add(var2)
	
	df_reduced = df.drop(columns=list(to_drop))
	
	print(f"\nTotal removed: {len(to_drop)} variables")
	print(f"Remaining: {df_reduced.shape[1]} variables")
	
	return df_reduced, list(to_drop)

def remove_correlated_hierarchical(df, threshold=0.9):
	"""
	Use hierarchical clustering to group correlated variables,
	keep one representative from each cluster.
	"""
	corr_matrix = df.corr().abs()
	distance_matrix = 1 - corr_matrix
	linkage_matrix = hierarchy.linkage(squareform(distance_matrix), method='average')
	
	clusters = hierarchy.fcluster(linkage_matrix, 1 - threshold, criterion='distance')
	cluster_df = pd.DataFrame({
		'variable': df.columns,
		'cluster': clusters})
	to_keep = []
	to_drop = []
	for cluster_id in np.unique(clusters):
		cluster_vars = cluster_df[cluster_df['cluster'] == cluster_id]['variable'].tolist()
		if len(cluster_vars) > 1:
			# Keep variable with highest variance
			variances = df[cluster_vars].var()
			keep_var = variances.idxmax()
			to_keep.append(keep_var)
			to_drop.extend([v for v in cluster_vars if v != keep_var])
			print(f"Cluster {cluster_id}: {cluster_vars}")
			print(f"  Keeping: {keep_var}")
		else:
			to_keep.append(cluster_vars[0])
	df_reduced = df[to_keep]
	return(df_reduced, to_drop)

def build_covariates_from_training(covariates, train_index):
	"""Build the age/sex design using levels and centring from training only."""
	train_covariates = covariates.iloc[train_index]
	sex_levels = np.sort(train_covariates['Sex'].unique())
	if not set(covariates['Sex'].unique()).issubset(set(sex_levels)):
		raise ValueError("The test set contains a Sex category absent from training")

	sex = pd.Categorical(covariates['Sex'], categories=sex_levels)
	sex_dummies = pd.get_dummies(sex, drop_first=True, dtype=float).to_numpy()
	sex_dummies = sex_dummies - np.mean(sex_dummies[train_index], axis=0)
	age = covariates['Age'].to_numpy(dtype=float)
	age = age - np.mean(age[train_index])
	return(np.column_stack((sex_dummies, age)))


def regression_reduce_data(endog, exog, train_index):
	"""Estimate covariate effects in training and apply them to every subject."""
	endog = np.asarray(endog, dtype=float)
	X_ = stack_ones(exog)
	a = cy_lin_lstsqr_mat(X_[train_index], endog[train_index])
	return(endog - np.dot(X_, a))


def scale_from_training(data, train_index):
	"""Estimate feature means and scales in training and apply them unchanged."""
	data = np.asarray(data, dtype=float)
	scaler = StandardScaler().fit(data[train_index])
	return(scaler.transform(data))

n_comp = 3
N_PERMUTATIONS = 5_000

output_dir = f"../01_scca_env-beha/n_comp{n_comp}_new_SES/"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)


pdenvironment = pd.read_csv("../0_dataset_All/env_data_0_new.csv")
pdenvironment.index = pdenvironment['eid'].values
pdenvironment = pdenvironment.drop(columns=['BuildingFraction'])
stddev_vars = [var for var in pdenvironment.columns if ('_stddev' in var or 'StndDev' in var or 'range' in var or 'Range' in var or 'std_dev' in var)]
pdenvironment = pdenvironment.drop(columns=stddev_vars)
pdenvironment = pdenvironment.iloc[:,1:]
pdenvironment_best, removed_vars = remove_correlated_bymissingness(pdenvironment)

# Newly added SES variables!!!
pdses = pd.read_csv("../0_dataset_All/SES_deprivation_7indices.csv").dropna()
pdses.index = pdses["eid"].values
pdses = pdses.iloc[:, 1:]
pdenvironment_best = pdenvironment_best.join(pdses, how="left")

pdbehav = pd.read_csv("../0_dataset_All/mental_health_0.csv")
pdbehav.index = pdbehav['eid'].values
pdbehav = pdbehav.drop(columns=['Seen a doctor (GP)', 'Seen a psychiatrist'])
pdbehav = pdbehav.iloc[:,1:]

pdcovariates = pd.read_excel("../0_dataset_All/covariants.xlsx").drop(columns=['BMI'])
pdcovariates.index = pdcovariates['eid'].values
pdcovariates = pdcovariates.iloc[:,1:]

# subset for subjects with non-missing data
pdenvironment = pdenvironment_best[np.mean(np.isfinite(pdenvironment_best.iloc[:].values),1) ==1]
print("pdenvironment subset: ", pdenvironment.shape)
pdbehav = pdbehav[np.mean(np.isfinite(pdbehav.iloc[:].values),1) ==1]
print("pdbehav subset: ", pdbehav.shape)
pdcovariates = pdcovariates[np.mean(np.isfinite(pdcovariates.iloc[:].values),1) ==1]
print("pdcovariates subset: ", pdcovariates.shape)

# better scaling
pdbehav = normalize_ordinals(pdbehav)

# pdseasons = pd.read_csv("../0_dataset_env-beha/recruitment_season.csv").dropna()
subject_list = []
subject_list.append(np.array(pdbehav.index))
subject_list.append(np.array(pdenvironment.index))
subject_list.append(np.array(pdcovariates.index))
common_items = set(subject_list[0])
for arr in subject_list[1:]:
	common_items = common_items.intersection(arr)
subset_subjects = np.sort(list(common_items))
print("Final number of subs: ", len(subset_subjects))
# Final number of subs:  303049

pdenvironment = pdenvironment.loc[subset_subjects]
pdbehav = pdbehav.loc[subset_subjects]
pdcovariates = pdcovariates.loc[subset_subjects]

# set scheme to horst so the canonical correlations are always positive
model = parallel_sgcca(n_permutations=N_PERMUTATIONS,scheme = 'horst', n_jobs=16)

# whether to group by sex or not or others
# n_samples = len(view_behav_reduced)
# group = np.ones(n_samples, dtype=int)
group = np.array(pdcovariates.Sex)

model.create_nfold(group, verbose=True, n_fold=10, holdout=0.3)

# Estimate age/sex effects and scaling parameters from the training set only,
# then apply the fitted transformations unchanged to the held-out test set.
covariates = build_covariates_from_training(pdcovariates, model.train_index_)
view_behav_reduced = regression_reduce_data(
	pdbehav.iloc[:], covariates, model.train_index_)
view_env_scaled = scale_from_training(pdenvironment.iloc[:], model.train_index_)
view_env_reduced = regression_reduce_data(
	view_env_scaled, covariates, model.train_index_)

views_all = []
views_all.append(scale_from_training(view_behav_reduced, model.train_index_))
views_all.append(scale_from_training(view_env_reduced, model.train_index_))

# # load model
# model = pickle_load_model(os.path.join(output_dir, "model_sgcca_tris.pkl"))

model.fit_model(views=views_all, n_components=n_comp, l1_sparsity=np.array([1.0, 0.3]))
np.savetxt(os.path.join(output_dir, 'training_ids.txt'), pdbehav.index[model.train_index_].values, fmt='%d')
np.savetxt(os.path.join(output_dir, 'test_ids.txt'), pdbehav.index[model.test_index_].values, fmt='%d')

for c in range(n_comp):
	print("comp%d train: " % int(c+1), pearsonr(model.train_scores_[0,:,c], model.train_scores_[1,:,c]))
	print("comp%d test: " % int(c+1), pearsonr(model.test_scores_[0,:,c], model.test_scores_[1,:,c]))
	
with open(os.path.join(output_dir,'results.txt'), 'w') as file:
	for c in range(n_comp):
		print("Component %d" % (c+1), file=file)
		print("Training", file=file)
		print(pearsonr(model.train_scores_[0,:,c], model.train_scores_[1,:,c]), file=file)
		print("Test", file=file)
		print(pearsonr(model.test_scores_[0,:,c], model.test_scores_[1,:,c]), file=file)


sites = pdcovariates['Assessment_centre'].values[model.train_index_]
usites = np.unique(sites)
for c in range(n_comp):
    print(f"Component {c+1}: Clinical")
    for site in usites:
        print(site, np.mean(model.train_scores_[0, sites == site, c]), np.std(model.train_scores_[0, sites == site, c]))
    print(f"Component {c+1}: Environmental")
    for site in usites:
        print(site, np.mean(model.train_scores_[1, sites == site, c]), np.std(model.train_scores_[1, sites == site, c]))

    temp_df = pd.DataFrame({'score_env': model.train_scores_[1, :, c], 'site': sites})
    modeltemp = ols('score_env ~ C(site)', data=temp_df).fit()
    print(f"ANOVA for Component {c+1} environmental scores")
    print(modeltemp.summary())
    anova_table = sm.stats.anova_lm(modeltemp)
    print(anova_table)
# There's a massive effect of site on the environmental variables.

scores = model.train_scores_
scores_test = model.test_scores_

pdOUT = pd.DataFrame()
for i in range(n_comp):
	pdOUT['eid'] = pdbehav.index[model.train_index_].values
	pdOUT['Environmental [Comp %d]' % (i + 1)] = scores[1,:,i]
	pdOUT['Behavioral [Comp %d]' % (i + 1)] = scores[0,:,i]
pdOUT.to_csv(os.path.join(output_dir, "Train_Comps.csv"), index=None)

pdOUT = pd.DataFrame()
for i in range(n_comp):
	pdOUT['eid'] = pdbehav.index[model.test_index_].values
	pdOUT['Environmental [Comp %d]' % (i + 1)] = scores_test[1,:,i]
	pdOUT['Behavioral [Comp %d]' % (i + 1)] = scores_test[0,:,i]
pdOUT.to_csv(os.path.join(output_dir, "Test_Comps.csv"), index=None)


for c in range(n_comp):
	print("Component %d Clincal view weights:" % int(c+1))
	print(pdbehav.columns[model.model_obj_.weights_[0][:,c] != 0])
	print(model.model_obj_.weights_[0][:,c][model.model_obj_.weights_[0][:,c] != 0])
	
	pdOUT = pd.DataFrame()
	pdOUT['Clincal varaiable'] = pdbehav.columns[model.model_obj_.weights_[0][:,c] != 0]
	pdOUT['Clincal weight_comp%d' % int(c+1)] = model.model_obj_.weights_[0][:,c][model.model_obj_.weights_[0][:,c] != 0]

	pdOUT.to_csv(os.path.join(output_dir, "Clincal_weights%d.csv" % int(c+1)), index=None)

	pdOUT = pd.DataFrame()
	pdOUT['Clincal variable'] = pdbehav.columns[model.train_loadings_[0][:,c] != 0]
	pdOUT['Clincal loading_comp%d' % int(c+1)] = model.train_loadings_[0][:,c][model.train_loadings_[0][:,c] != 0]

	pdOUT.to_csv(os.path.join(output_dir, "Clincal_loadings%d.csv" % int(c+1)), index=None)

for c in range(n_comp):
	print("Component %d Environmental view weights:" % int(c+1))
	print(pdenvironment.columns[model.model_obj_.weights_[1][:,c] != 0])
	print(model.model_obj_.weights_[1][:,c][model.model_obj_.weights_[1][:,c] != 0])
	
	pdOUT = pd.DataFrame()
	pdOUT['Environmental_variable'] = pdenvironment.columns[model.model_obj_.weights_[1][:,c] != 0]
	pdOUT['Environmental_weight_comp%d' % int(c+1)] = model.model_obj_.weights_[1][:,c][model.model_obj_.weights_[1][:,c] != 0]

	pdOUT.to_csv(os.path.join(output_dir, "Environmental_weights%d.csv" % int(c+1)), index=None)

	pdOUT = pd.DataFrame()
	pdOUT['Environmental_variable'] = pdenvironment.columns[model.train_loadings_[1][:,c] != 0]
	pdOUT['Environmental_loading_comp%d' % int(c+1)] = model.train_loadings_[1][:,c][model.train_loadings_[1][:,c] != 0]

	pdOUT.to_csv(os.path.join(output_dir, "Environmental_loadings%d.csv" % int(c+1)), index=None)


### most important weights
for c in range(n_comp):
	print("Component %d Clincal view weights:" % int(c+1))
	print(pdbehav.columns[np.abs(model.model_obj_.weights_[0][:,c]) > 0.4])
	print(model.model_obj_.weights_[0][:,c][np.abs(model.model_obj_.weights_[0][:,c]) > 0.4])


for c in range(n_comp):
	print("Component %d Environmental view weights:" % int(c+1))
	print(pdenvironment.columns[np.abs(model.model_obj_.weights_[1][:,c]) > 0.4])
	print(model.model_obj_.weights_[1][:,c][np.abs(model.model_obj_.weights_[1][:,c]) > 0.4])


for c in range(n_comp):
	print("Component %d Clincal view loading:" % int(c+1))
	print(pdbehav.columns[np.abs(model.train_loadings_[0][:,c]) > 0.6])
	print(model.train_loadings_[0][:,c][np.abs(model.train_loadings_[0][:,c]) > 0.6])


for c in range(n_comp):
	print("Component %d Environmental view loading:" % int(c+1))
	print(pdenvironment.columns[np.abs(model.train_loadings_[1][:,c]) > 0.6])
	print(model.train_loadings_[1][:,c][np.abs(model.train_loadings_[1][:,c]) > 0.6])


for i in range(n_comp):
	plot_scatter_histogram(x = scores[1,:,i], y = scores[0,:,i], 
									ylabel="Behavioral [Comp %d]" % (i + 1), xlabel="Environmental [Comp %d]" % (i + 1),
									png_basename=output_dir+"Scatter_Histogram_Comp%d_training.png" % (i + 1))
	plot_scatter_histogram(x = scores_test[1,:,i], y = scores_test[0,:,i],
									ylabel="Behavioral [Comp %d]" % (i + 1), xlabel="Environmental [Comp %d]" % (i + 1), 
									png_basename=output_dir+"Scatter_Histogram_Comp%d_test.png" % (i + 1))

# save model
pickle_save_model(model, os.path.join(output_dir, "model_sgcca_tris.pkl"))
# # load model
# model = pickle_load_model(os.path.join(output_dir, "model_sgcca_tris.pkl"))
# # # scores = model.train_scores_
# # # scores_test = model.test_scores_

# # # for i in range(n_comp):
# # # 	plot_scatter_histogram(x = scores[1,:,i], y = scores[0,:,i], 
# # # 									ylabel="Behavioral [Comp %d]" % (i + 1), xlabel="Environmental [Comp %d]" % (i + 1),
# # # 									png_basename=output_dir+"Scatter_Histogram_Comp%d_training.png" % (i + 1))
# # # 	plot_scatter_histogram(x = scores_test[1,:,i], y = scores_test[0,:,i],
# # # 									ylabel="Behavioral [Comp %d]" % (i + 1), xlabel="Environmental [Comp %d]" % (i + 1), 
# # # 									png_basename=output_dir+"Scatter_Histogram_Comp%d_test.png" % (i + 1))
	

# # plot_ncomponents(model, views_all, max_n_comp=3, l1_sparsity=np.array([0.3, 0.3]), labels=['Psychiatric view', 'Environmental view'], png_basename=os.path.join(output_dir, 'n_components_train.png'))

# # model.train_index_ = model.test_index_
# # plot_ncomponents(model, views_all, max_n_comp=3, l1_sparsity=np.array([0.3, 0.3]), labels=['Psychiatric view', 'Environmental view'], png_basename=os.path.join(output_dir, 'n_components_test.png'))

print(f"5.4) permuting model {N_PERMUTATIONS} times ...")
model.n_permutations = N_PERMUTATIONS
model.run_parallel_permute_model()

with open(os.path.join(output_dir,'results_permutaion.txt'), 'w') as file:
		for c in range(n_comp):
			print("Train: ", file=file)
			print(model.perm_stat_train_z_, file=file)
			print(model.perm_stat_train_p_, file=file)
			print("FDR correction: ", file=file)
			print(fdrcorrection(model.perm_stat_train_p_), file=file)
			print("Test", file=file)
			print(model.perm_stat_test_z_, file=file)
			print(model.perm_stat_test_p_, file=file)
			print("FDR correction: ", file=file)
			print(fdrcorrection(model.perm_stat_test_p_), file=file)
			print("\n", file=file)

