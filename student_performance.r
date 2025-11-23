# imported libraries
library(caret)
library(randomForest)
library(naivebayes)
library(ggplot2)
library(tidyverse)
library(dplyr)
library(corrplot)
library(GGally)
library(ROCR)
### NOTE FOR ALL GROUP MEMBERS
# Put in the correct path to your students performance file

path <- '/Users/Duncan/Downloads/StudentsPerformance.csv'
if(!file.exists(path)) stop("Data file not found at: ", path)

# load data
uncleaned_data <- read.csv(path)


# ......................... NOTE - Initial Data Inspection...........
# print first five rows 
head(uncleaned_data)

#print column names
print(sapply(df, class))

# print missing values per column
missing_values <- sapply(uncleaned_data, function(x) sum(is.na(x)))

print(missing_values)

# check for duplicates 
dupes <- nrow(uncleaned_data) - nrow(distinct(uncleaned_data))
print(dupes)

# number of numerical columns
number_of_columns <- uncleaned_data %>% select_if(is.numeric) %>% names()
print(number_of_columns)

# ..................... Exploratory Data Analysis (EDA) .....................
# Histograms for numeric
for (col in number_of_columns) {
  p <- ggplot(uncleaned_data, aes_string(col)) +
    geom_histogram(bins = 30, fill = "steelblue", color = "black", alpha = 0.7) +
    ggtitle(paste("Histogram of", col)) +
    theme_minimal()
  
  print(p)  
}

# Box plot
### NOTE - Group members should replace this path 
save_path <- "/Users/Duncan/Downloads/"

for (catc in cat_cols) {
  for (numc in number_of_columns) {
    p <- ggplot(df, aes_string(x = catc, y = numc)) +
      geom_boxplot(fill = "lightblue", color = "darkblue", alpha = 0.7) +
      ggtitle(paste("Boxplot of", numc, "by", catc)) +
      theme_minimal() +
      theme(
        axis.text.x = element_text(angle = 45, hjust = 1),
        plot.title = element_text(hjust = 0.5)
      )
    
    # Create a unique filename with full path
    file_name <- paste0(save_path, "boxplot_", numc, "_by_", catc, ".png")
    
    # Save the plot
    ggsave(filename = file_name, plot = p, width = 6, height = 4)
  }
}


# Correlation matrix

if(length(number_of_columns) > 1){
  corrm <- cor(uncleaned_data %>% select(all_of(number_of_columns)) %>% drop_na())
  
  # Use the save_path
  file_name <- paste0(save_path, "corrplot.png")
  png(file_name, width = 800, height = 600)
  corrplot(corrm, method = 'color', type = 'upper', tl.cex = 0.8)
  dev.off()
}


# Pairwise plot (a subset if too many numeric cols)
if(length(number_of_columns) <= 6){
  p <- ggpairs(uncleaned_data %>% select(all_of(number_of_columns)))
  
  # Use save_path
  file_name <- paste0(save_path, "pairwise_numeric.png")
  
  ggsave(filename = file_name, plot = p, width = 10, height = 10)
}

# Categorical distributions
for(catc in number_of_columns){
  p <- ggplot(df, aes_string(x = catc)) +
    geom_bar() +
    ggtitle(paste('Count of', catc)) +
    theme_minimal() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1))
  
  # Save using save_path
  file_name <- paste0(save_path, "count_", catc, ".png")
  ggsave(filename = file_name, plot = p, width = 6, height = 4)
}


# NOTE..................... Cleaning and Feature engineering ..................

# Standardise column names
cleanned_data <- uncleaned_data %>% rename_all(~str_replace_all(tolower(.), '\\s+', '_'))

# Create pass/fail based on average_score (>=50 pass) 
cleanned_data <- cleanned_data %>% mutate(pass = ifelse(average_score >= 50, 'pass', 'fail'))




# NOTE ..................... Modeling - Regression (predict Average Score)...........
# Partition dataset into training and testing
# 80% for training , 20% for testing
set.seed(42)
train_index <- createDataPartition(cleanned_data$average, p = 0.8, list = FALSE)
train_data <- cleanned_data[train_index,]
test_data <- cleanned_data[-train_index,]



# Feature set
predictors <- c(
  "gender",
  "race.ethnicity",
  "parental.level.of.education",
  "lunch",
  "test.preparation.course"
)
df_model <- cleanned_data %>%
  select(all_of(predictors), pass)


# Convert categorical features to factors
df_model <- df_model %>%
  mutate(across(all_of(predictors), as.factor))

# define fit / training control
fitControl <- trainControl(
  method = "cv",
  number = 5,
  verboseIter = FALSE,
  classProbs = TRUE
)

# NOTE..............Hyperparameter tuning ...............
#.........Grid search .............
grid <- expand.grid(mtry = c(2, 3, 4, 5))

set.seed(42)
rf_grid <- train(
  pass ~ .,
  data = train_data,
  method = "rf",
  trControl = fitControl,
  tuneGrid = grid,
  ntree = 500,
  metric = "ROC"
)
time_grid <- toc()

best_mtry_grid <- rf_grid$bestTune$mtry
pred_grid <- predict(rf_grid, test_data, type = "prob")[, "pass"]
auc_grid <- pROC::auc(pROC::roc(test_data$pass, pred_grid))

# ................. Random search ...................

random_grid <- data.frame(mtry = sample(1:5, 15, replace = TRUE))

set.seed(42)
rf_random <- train(
  pass ~ .,
  data = train_data,
  method = "rf",
  trControl = fitControl,
  tuneGrid = random_grid,
  ntree = 500,
  metric = "ROC"
)
time_random <- toc()

best_mtry_random <- rf_random$bestTune$mtry
pred_random <- predict(rf_random, test_data, type = "prob")[, "pass"]
auc_random <- pROC::auc(pROC::roc(test_data$pass, pred_random))

# ..................Bayesian Optimization...................
rf_bayes_objective <- function(mtry) {
  mtry <- round(mtry) 
  set.seed(42)
  model <- train(
    pass ~ .,
    data = train_data,
    method = "rf",
    trControl = trainControl(method = "cv", number = 5, classProbs = TRUE, summaryFunction = twoClassSummary),
    tuneGrid = data.frame(mtry = mtry),
    ntree = 500,
    metric = "ROC"
  )
  list(Score = model$results$ROC, Pred = 0)
}

tic("Bayesian Optimization")
bayes_opt <- BayesianOptimization(
  FUN = rf_bayes_objective,
  bounds = list(mtry = c(1L, 5L)),
  init_points = 5,
  n_iter = 10,
  acq = "ei",
  kappa = 2.576,
  eps = 0.0,
  verbose = TRUE
)
time_bayes <- toc()

best_mtry_bayes <- round(bayes_opt$Best_Par["mtry"])



# Train final model with best Bayesian mtry
set.seed(42)
rf_bayes_final <- train(
  pass ~ .,
  data = train_data,
  method = "rf",
  trControl = fitControl,
  tuneGrid = data.frame(mtry = best_mtry_bayes),
  ntree = 500,
  metric = "ROC"
)

pred_bayes <- predict(rf_bayes_final, test_data, type = "prob")[, "pass"]
auc_bayes <- pROC::auc(pROC::roc(test_data$pass, pred_bayes))

# ................Compare tuning models...............
comparison <- tibble(
  Method = c("Grid Search", "Random Search", "Bayesian Optimization"),
  Best_mtry = c(best_mtry_grid, best_mtry_random, best_mtry_bayes),
  Test_AUC = round(c(auc_grid, auc_random, auc_bayes), 4),
  Models_Trained = c(nrow(rf_grid$results), nrow(rf_random$results), bayes_opt$History %>% nrow()),
  Tuning_Time_sec = round(c(
    as.numeric(time_grid$toc - time_grid$tic),
    as.numeric(time_random$toc - time_random$tic),
    as.numeric(time_bayes$toc - time_bayes$tic)
  ), 2)
) %>% arrange(desc(Test_AUC))

print(comparison)

# NOTE ........... Training Machine learning Model ..............

# Using logistic Regression 
log_fit <- train(
  pass ~ .,
  data = train_data,
  method = "glm",
  family = "binomial",
  trControl = fitControl,
  metric = "ROC"
)

# Random Forest
rf_fit <- train(
  pass ~ .,
  data = train_data,
  method = "rf",
  trControl = fitControl,
  metric = "ROC",
  ntree = 500
)

# XGBoost
xgb_fit <- train(
  pass ~ .,
  data = train_data,
  method = "xgbTree",
  trControl = fitControl,
  metric = "ROC"
)


# KNN 
knn_fit <- train(
  pass ~ .,
  data = train_data,
  method = "knn",
  trControl = fitControl,
  metric = "ROC",
  tuneLength = 10
)

# SVM (Support Vector Machine)
svm_fit <- train(
  pass ~ .,
  data = train_data,
  method = "svmRadial",
  trControl = fitControl,
  metric = "ROC",
  tuneLength = 10
)




# NOTE .................... Model Evaluation .....................

models <- list(
  Logistic = log_fit,
  RandomForest = rf_fit,
  XGBoost = xgb_fit,
  KNN = knn_fit,
  SVM = svm_fit
)



results_extended <- map_df(models, function(m) {
  
  # Define consistent factor levels
  levels <- c("pass", "fail")
  
  # Predicted class & probabilities
  pred_class <- factor(predict(m, test_data), levels = levels)
  reference  <- factor(test_data$pass, levels = levels)
  pred_prob  <- predict(m, test_data, type = "prob")[, "pass"]
  
  # Confusion matrix
  cm <- confusionMatrix(pred_class, reference, positive = "pass")
  
  # ROC / AUC
  roc_obj <- prediction(pred_prob, reference == "pass")
  auc <- performance(roc_obj, "auc")@y.values[[1]]
  
  # Precision, Recall, F1
  precision <- cm$byClass["Precision"]
  recall    <- cm$byClass["Recall"]
  f1        <- 2 * (precision * recall) / (precision + recall)
  
  tibble(
    Accuracy = cm$overall["Accuracy"],
    Kappa = cm$overall["Kappa"],
    Sensitivity = cm$byClass["Sensitivity"],
    Specificity = cm$byClass["Specificity"],
    Precision = precision,
    Recall = recall,
    F1 = f1,
    AUC = as.numeric(auc)
  )
  
}, .id = "Model")

print(results_extended)

# write resukts into a new file
write_csv(results_extended, "/Users/Duncan/Downloads/model_metrics.csv")

varImpPlot(rf_fit$finalModel, main = "", cex = 0.9)
# Save exactly like this:
png("varimp_plot.png", width = 800, height = 600, res = 300)
varImpPlot(rf_fit$finalModel, main = "Variable Importance (Random Forest)")
dev.off()


