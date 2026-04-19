Homework 2: Feature Selection for Sentiment Analysis

1. Dependencies
Language: Python 3.10+
Required Libraries: Standard Python libraries (csv, os, math, collections) and matplotlib. 

2. Setup Instructions

   # 1. Clone or extract the submission zip file
   # 2. Navigate to the project directory
   # 3. Ensure that the required data files ('train.csv', 'test.csv', and 'EN-Stopwords.txt') are placed in the exact same directory as main.py.
   # 4. Install dependencies 

3. How to run
    following command in bash

    "python main.py"

Reference:
In main.py, the script automatically performs a parameter search for 'min_df' ranging from 5 to 30. If you want to test a different range, please change the values in range(5, 31) inside the main loop.
