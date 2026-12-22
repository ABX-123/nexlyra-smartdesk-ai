import pandas as pd
import joblib

def get_resources():

     original_dataframe = None
     pipeline = None

     #temporary hardcoding
     df_path = '../data/Nexlyra_SmartDesk_AI_100000x30.csv'
     pipeline_path = '../models/improved_pipeline_model.pkl'

     try:
          original_dataframe = pd.read_csv(df_path)
     except FileNotFoundError as e:
          raise FileNotFoundError(f"dataframe file not found: {df_path}")

     try:
          pipeline = joblib.load(pipeline_path)
     except FileNotFoundError as e:
          raise FileNotFoundError(f"pipeline file not found: {pipeline_path}")

     helper = HelperClass(original_dataframe, pipeline)
     
     return helper

############################
#helper class

class HelperClass:

     threshold = 0.4

     def __init__(self, original_dataframe, pipeline):
        self.__original_dataframe = original_dataframe
        #self.__ranges = original_dataframe.groupby("sentiment_label")["sentiment_score"].agg(["min", "max"])

        self.__support_ticket = None
        self.__pipeline = pipeline

     def feature_categories(self, feature: str) -> list:
          return self.__original_dataframe[feature].dropna().unique().tolist()

     def feature_min(self, feature: str):
          return self.__original_dataframe[feature].min()
     
     def feature_max(self, feature: str):
          return self.__original_dataframe[feature].max()

     @staticmethod
     def sentiment_score_to_label(score):

          if score < -1 or score > 1:
               raise ValueError(f'sentiment_score should be between -1 and 1, got {score}')

          if score >= -1 and score <= -0.25:
               return 'Negative'
          if score > -0.25 and score < 0.25:
               return 'Neutral'
          if score >= 0.25 and score <= 1:
               return 'Positive'

     #return the risk level and the guidance message
     @classmethod
     def get_risk(cls, breach_prob: float) -> tuple[str, str]:

          #not sure if necessary
          #if breach_prob < 0 or breach_prob > 1:
               #raise ValueError(f'Breach probability should be between 0 and 1, got {breach_prob:.2f}')

          if breach_prob >= 0 and breach_prob < cls.threshold:
               return 'Low-risk', 'processing as usual.'
     
          elif breach_prob >= cls.threshold and breach_prob < 0.6:
               return 'Medium-risk', 'in standard review.'
     
          elif breach_prob >= 0.6 and breach_prob <= 1:
               return 'High-risk', 'a quick review is needed!'

     def __build_support_ticket(self, raw_data: dict) -> pd.DataFrame:

          self.__validate_columns(raw_data)

          support_ticket = pd.DataFrame([dict(raw_data)])

          #get label and insert it after sentiment_score
          label = HelperClass.sentiment_score_to_label(raw_data['sentiment_score'])
          loc = support_ticket.columns.get_loc('sentiment_score') + 1
          support_ticket.insert(loc, 'sentiment_label', label)

          support_ticket['business_hours_received'] =\
          int(raw_data['business_hours_received'])

          support_ticket['sentiment_score_missing'] = 0

          return support_ticket

     def breach_results(self, raw_data: dict) -> tuple[float, bool]:

          self.__support_ticket = self.__build_support_ticket(raw_data)
          breach_prob = self.__pipeline.predict_proba(self.__support_ticket)[0, 1]

          is_breached = breach_prob >= self.threshold

          return breach_prob, is_breached

     def __validate_columns(self, raw_data: dict):

          #get required columns from the pipeline preprocessor
          active_col_set =\
          {col for _, trans, cols in self.__pipeline.named_steps.\
               preprocessor.transformers_ if trans != 'drop' for col in cols}

          #exclude the 2 deduced types
          active_col_set = active_col_set - {'sentiment_label', 'sentiment_score_missing'}

          missing = active_col_set - raw_data.keys()

          if missing:
               raise ValueError(f"columns are missing: {missing}")
          
############################

def main():

     print("Running helper_script directly")

     import pandas as pd

     original_dataframe = pd.read_csv('../data/Nexlyra_SmartDesk_AI_100000x30.csv')
     helper = HelperClass(original_dataframe)

     assert helper.sentiment_score_to_label(-1) == 'Negative'
     assert helper.sentiment_score_to_label(-0.99) == 'Negative'
     assert helper.sentiment_score_to_label(-0.2500001) == 'Negative'
     assert helper.sentiment_score_to_label(-0.25) == 'Negative'
     assert helper.sentiment_score_to_label(-0.24999) == 'Neutral'
     assert helper.sentiment_score_to_label(0.249999) == 'Neutral'
     assert helper.sentiment_score_to_label(0.25) == 'Positive', f"expected Positive, got {helper.sentiment_score_to_label(0.25)}"
     assert helper.sentiment_score_to_label(0.2500001) == 'Positive'
     assert helper.sentiment_score_to_label(0.99) == 'Positive'
     assert helper.sentiment_score_to_label(1) == 'Positive'

     try:
          print(helper.sentiment_score_to_label(1.0001))
     except ValueError as e:
          print(e)

     try:
          print(helper.sentiment_score_to_label(-1.0001))
     except ValueError as e:
          print(e)

if __name__ == "__main__":
    main()