# Load data
zing <- read.csv("C:/Users/abdul/OneDrive/Desktop/MDX/CST4225 - Applied Data Science Lifecycle/Final Hackathon/Zing_Customer_Dataset1 - Zing_Customer_Dataset1.csv")

# Initial exploration
str(zing)
summary(zing)

#=====================================================================
# STEP 1: CREATE DEPENDENT VARIABLE
#=====================================================================

# Create rfm_category: Good if RFM.Score > 3, Bad otherwise
zing$rfm_category <- ifelse(is.na(zing$RFM.Score), NA,
                            ifelse(zing$RFM.Score > 3, "Good", "Bad"))
zing$rfm_category <- factor(zing$rfm_category, levels = c("Good", "Bad"))

# Check distribution
table(zing$rfm_category, useNA = "ifany")

#=====================================================================
# STEP 2: DATA CLEANING
#=====================================================================

# Convert to factors
zing$Gender <- factor(zing$Gender)
zing$Active.on.Social.Media <- factor(zing$Active.on.Social.Media, levels = c("No", "Yes"))
zing$Profile.Picture.on.Social.Media <- factor(zing$Profile.Picture.on.Social.Media, levels = c("No", "Yes"))
zing$Payback.Status <- factor(zing$Payback.Status)

# Ensure numeric columns are numeric
zing$Age <- as.numeric(zing$Age)
zing$Years.with.Firm <- as.numeric(zing$Years.with.Firm)
zing$Average.Transactions.per.Month <- as.numeric(zing$Average.Transactions.per.Month)
zing$Credit.Balance..AED. <- as.numeric(zing$Credit.Balance..AED.)

# Handle missing values in predictors
zing$Age[is.na(zing$Age)] <- median(zing$Age, na.rm = TRUE)
zing$Years.with.Firm[is.na(zing$Years.with.Firm)] <- median(zing$Years.with.Firm, na.rm = TRUE)
zing$Average.Transactions.per.Month[is.na(zing$Average.Transactions.per.Month)] <- median(zing$Average.Transactions.per.Month, na.rm = TRUE)

# Remove rows with missing target variable
zing <- zing[!is.na(zing$rfm_category), ]

# Handle outliers: Cap Average Transactions at 99th percentile
cap_value <- quantile(zing$Average.Transactions.per.Month, 0.99, na.rm = TRUE)
zing$Average.Transactions.per.Month[zing$Average.Transactions.per.Month > cap_value] <- cap_value

# Verify cleaning
str(zing)
summary(zing$Average.Transactions.per.Month)

#=====================================================================
# STEP 3: BASELINE MODELS (4 variables only)
#=====================================================================

# Train/Test Split (70/30) with seed for reproducibility
set.seed(123)
n <- nrow(zing)
train_index <- sample(seq_len(n), size = round(0.7 * n), replace = FALSE)
train <- zing[train_index, ]
test  <- zing[-train_index, ]

# ------------------- BASELINE LOGISTIC REGRESSION -------------------
log_baseline <- glm(rfm_category ~ Age + Years.with.Firm + Gender + 
                      Average.Transactions.per.Month,
                    data = train,
                    family = binomial)

# Model summary
summary(log_baseline)

# Predict on test set (cutoff = 0.5)
log_base_prob <- predict(log_baseline, newdata = test, type = "response")
log_base_pred <- ifelse(log_base_prob >= 0.5, "Good", "Bad")
log_base_pred <- factor(log_base_pred, levels = levels(test$rfm_category))

# Confusion matrix and accuracy
log_base_cm <- table(Predicted = log_base_pred, Actual = test$rfm_category)
log_base_cm
log_base_accuracy <- sum(diag(log_base_cm)) / sum(log_base_cm)
cat("Baseline Logistic Regression Accuracy:", round(log_base_accuracy, 4), "\n")

# ------------------- BASELINE DECISION TREE -------------------
library(rpart)

tree_baseline <- rpart(rfm_category ~ Age + Years.with.Firm + Gender + 
                         Average.Transactions.per.Month,
                       data = train,
                       method = "class")

# Print tree structure
tree_baseline

# Predict on test set
tree_base_pred <- predict(tree_baseline, newdata = test, type = "class")

# Confusion matrix and accuracy
tree_base_cm <- table(Predicted = tree_base_pred, Actual = test$rfm_category)
tree_base_cm
tree_base_accuracy <- sum(diag(tree_base_cm)) / sum(tree_base_cm)
cat("Baseline Decision Tree Accuracy:", round(tree_base_accuracy, 4), "\n")

#=====================================================================
# STEP 4: IMPROVED MODEL
#=====================================================================

# ------------------- FEATURE ENGINEERING -------------------
# Creating new feature: Transactions normalized by customer tenure
# Adding 1 to avoid division by zero for new customers
zing$trans_per_year <- zing$Average.Transactions.per.Month / (zing$Years.with.Firm + 1)

# Credit utilization ratio (how much of the 1000 AED credit they've used)
zing$credit_used_ratio <- (1000 - zing$Credit.Balance..AED.) / 1000

# Social media engagement score
zing$social_score <- as.numeric(zing$Active.on.Social.Media == "Yes") + 
  as.numeric(zing$Profile.Picture.on.Social.Media == "Yes") + 
  (zing$Number.of.Referrals / 10)

# Payback reliability (1 if paid back, 0 if defaulted)
zing$paid_back <- ifelse(zing$Payback.Status == "Default", 0, 1)

summary(zing$trans_per_year)
summary(zing$credit_used_ratio)
summary(zing$social_score)
summary(zing$paid_back)

# Re-split data with new features (using same seed)
set.seed(123)
train_index <- sample(seq_len(n), size = round(0.7 * n), replace = FALSE)
train <- zing[train_index, ]
test  <- zing[-train_index, ]

# ------------------- IMPROVED LOGISTIC REGRESSION -------------------
log_improved <- glm(rfm_category ~ Age + Years.with.Firm + Gender + 
                      Average.Transactions.per.Month + trans_per_year +
                      credit_used_ratio + social_score + paid_back,
                    data = train,
                    family = binomial)

# Model summary
summary(log_improved)

# Predict probabilities
log_imp_prob <- predict(log_improved, newdata = test, type = "response")

# Helper function for evaluation at different cutoffs
evaluate <- function(probs, cutoff, actual_labels) {
  pred <- ifelse(probs >= cutoff, "Good", "Bad")
  pred <- factor(pred, levels = levels(actual_labels))
  cm <- table(Predicted = pred, Actual = actual_labels)
  acc <- sum(diag(cm)) / sum(cm)
  list(confusion = cm, accuracy = acc)
}

# Test multiple probability cutoffs
eval_04 <- evaluate(log_imp_prob, 0.4, test$rfm_category)
eval_05 <- evaluate(log_imp_prob, 0.5, test$rfm_category)
eval_06 <- evaluate(log_imp_prob, 0.6, test$rfm_category)

cat("\n--- IMPROVED LOGISTIC REGRESSION ---\n")
cat("Cutoff 0.4:\n"); print(eval_04$confusion); cat("Accuracy:", round(eval_04$accuracy, 4), "\n\n")
cat("Cutoff 0.5:\n"); print(eval_05$confusion); cat("Accuracy:", round(eval_05$accuracy, 4), "\n\n")
cat("Cutoff 0.6:\n"); print(eval_06$confusion); cat("Accuracy:", round(eval_06$accuracy, 4), "\n\n")

# ------------------- IMPROVED DECISION TREE -------------------
tree_improved <- rpart(rfm_category ~ Age + Years.with.Firm + Gender + 
                         Average.Transactions.per.Month + trans_per_year +
                         credit_used_ratio + social_score + paid_back,
                       data = train,
                       method = "class",
                       control = rpart.control(cp = 0.01, minsplit = 20))

# Predict on test set
tree_imp_pred <- predict(tree_improved, newdata = test, type = "class")

# Confusion matrix and accuracy
tree_imp_cm <- table(Predicted = tree_imp_pred, Actual = test$rfm_category)
tree_imp_accuracy <- sum(diag(tree_imp_cm)) / sum(tree_imp_cm)

cat("\n--- IMPROVED DECISION TREE ---\n")
print(tree_imp_cm)
cat("Accuracy:", round(tree_imp_accuracy, 4), "\n")

#=====================================================================
# FINAL COMPARISON
#=====================================================================

cat("\n=== MODEL COMPARISON ===\n")
cat("Baseline Logistic Regression Accuracy:", round(log_base_accuracy, 4), "\n")
cat("Baseline Decision Tree Accuracy:", round(tree_base_accuracy, 4), "\n")
cat("Improved Logistic Regression Accuracy (cutoff 0.5):", round(eval_05$accuracy, 4), "\n")
cat("Improved Decision Tree Accuracy:", round(tree_imp_accuracy, 4), "\n")