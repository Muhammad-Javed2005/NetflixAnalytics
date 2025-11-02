import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sn



# Load Data...
data = pd.read_csv("netflix_titles.csv" , encoding= "latin1")
print(data.head(3))



# Save data in .json...
data.to_json("Netflix_Title.json" , orient = "records" , indent = 4)



# Find Nan value in data...

print("\n4. Count of Non-Missing Values per Column:")
print(data.isnull().sum())




# Clean Data....

random_directors = [         
    "Javed", "Fabha", "Mehwish", "Samia", "Qurratulain",
    "Zunaira", "Anus", "Ammad", "Rafay", "Muzna"
]


data['director'] = data['director'].apply(
    lambda x: np.random.choice(random_directors) if pd.isna(x) else x
)


random_countries = [
    "United States", "India", "United Kingdom", "Canada", "France",
    "Germany", "Australia", "Japan", "South Korea", "Spain",
    "Italy", "Mexico", "Brazil", "Pakistan", "Turkey",
    "Egypt", "Nigeria", "China", "Russia", "UAE"
]


data["country"] = data["country"].apply(
    lambda x: np.random.choice(random_countries) if pd.isna(x) else x
    )


random_cast = [
    "Driano Zumbo", "Rachel Khoo", "Nasty C", "Millie Bobby Brown", "Finn Wolfhard",
    "Noah Centineo", "Lana Condor", "Zac Efron", "Priyanka Chopra", "Anya Taylor-Joy",
    "Chris Hemsworth", "Radhika Apte", "Pedro Pascal", "Henry Cavill", "Emma Mackey",
    "Winona Ryder", "Gaten Matarazzo", "Stray Kids", "Maitreyi Ramakrishnan", "Simu Liu"
]

data["cast"] = data["cast"].apply(
    lambda x: np.random.choice(random_cast) if pd.isna(x) else x
)


random_date_added = ["March 3, 2019", "July 22, 2020", "November 11, 2022"]

data["date_added"] = data["date_added"].apply(
    lambda x: np.random.choice(random_date_added) if pd.isna(x) else x
)


random_rating = ["TV-14" , "TV-MA" ,"PG" , "R"]

data["rating"] = data["rating"].apply(
    lambda x: np.random.choice(random_rating) if pd.isna(x) else x
)




# Check the all Nan values in the data is fill
print("All Nan value  is filled by random data....")
print(data.isnull().sum())




# 1. Type bar plot (Movie vs TV Show)


type_count = data["type"].value_counts()
plt.figure(figsize=(6,4))
plt.bar(type_count.index , type_count.values , color = ["skyblue" ,"orange"])
plt.title("Type of Movies/TV Series")
plt.xlabel("Type")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("movies_vs_tvshows.png")
plt.show()




# 2. Rating pie chart...


rating_counts = data["rating"].value_counts()
plt.figure(figsize=(6,4))
plt.pie(rating_counts , labels = rating_counts.index , autopct = "%1.1f%%" )
plt.title("Percentage of Content Rating")
plt.tight_layout()
plt.savefig("content_rating.png")
plt.show()




# 3. Movie duration histogram....


movie_df = data[data["type"] == "Movie"].copy()
movie_df["duration_int"] = movie_df["duration"].str.replace(" min" ,"").astype(int)

plt.figure(figsize=(8,6))
plt.hist(movie_df["duration_int"] , bins = 30 , alpha = 0.7
         , color = "skyblue" , edgecolor = "black")
plt.title("Duration of Movies")
plt.xlabel("Duration (in minutes)")
plt.ylabel("Number of Movies")
plt.tight_layout()
plt.savefig("movie_duration_histogram.png")
plt.show()



# 4. TV Show season histogram....


tv_df = data[data["type"] == "TV Show"].copy()
tv_df["duration_cleaned"] = tv_df["duration"].fillna("0").str.replace(" Seasons?", "", regex=True)
tv_df["duration_int2"] = tv_df["duration_cleaned"].astype(int)


plt.figure(figsize=(8,6))
plt.hist(tv_df["duration_int2"] , bins = 30 , alpha = 0.7
         , color = "purple" , edgecolor = "black")
plt.title("Seasons of TV show")
plt.xlabel("Seasons")
plt.ylabel("Number of TV show")
plt.tight_layout()
plt.savefig("TV_show_season_histogram.png")
plt.show()



# Release year scatter


release_years = data["release_year"].value_counts()
plt.figure(figsize=(8,6))
plt.scatter(release_years.index , release_years.values , color = "green")
plt.title("Release years VS Number of show")
plt.xlabel("Release Year")
plt.ylabel("Number of Show")
plt.tight_layout()
plt.savefig("release_year.png")
plt.show()




# Country-wise content


country_counts = data["country"].value_counts().head(20)
plt.figure(figsize=(8,6))
plt.barh(country_counts.index , country_counts.values , color = "blue")
plt.title("Country VS Number of show")
plt.xlabel("Country")
plt.ylabel("Number of Show")
plt.tight_layout()
plt.savefig("country.png")
plt.show()


# Movies by Year


grouped = data.groupby(["release_year", "type"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].bar(grouped.index, grouped["Movie"], color="red")
ax[0].set_title("Movies by Year")
ax[0].set_xlabel("Year")
ax[0].set_ylabel("Number of Movies")

ax[1].bar(grouped.index, grouped["TV Show"], color="black")
ax[1].set_title("TV Shows by Year")
ax[1].set_xlabel("Year")
ax[1].set_ylabel("Number of TV Shows")

plt.suptitle("Comparison of Movies and TV Shows by Release Year", fontsize=14)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("content_by_years.png")
plt.show()



# Genre-wise bar chart


top_genres = data['listed_in'].str.split(', ').explode().value_counts().head(15)
plt.figure(figsize=(10,6))
plt.barh(top_genres.index, top_genres.values, color="darkorange")
plt.title("Top 15 Genres on Netflix")
plt.xlabel("Number of Titles")
plt.tight_layout()
plt.savefig("top_genres.png")
plt.show()


# Heatmap of Ratings Over Years


heatmap_data = pd.crosstab(data['release_year'], data['rating'])
plt.figure(figsize=(12, 6))
sn.heatmap(heatmap_data, cmap="YlGnBu", linewidths=0.5)
plt.title("Heatmap of Ratings Over Years")
plt.xlabel("Rating")
plt.ylabel("Release Year")
plt.tight_layout()
plt.savefig("heatmap_rating_vs_year.png")
plt.show()

# Average Movie Duration Over Years


movie_df["release_year"] = pd.to_numeric(movie_df["release_year"], errors="coerce")
avg_duration = movie_df.groupby("release_year")["duration_int"].mean()

plt.figure(figsize=(10, 6))
avg_duration.plot()
plt.title("Average Movie Duration Over Years")
plt.xlabel("Release Year")
plt.ylabel("Average Duration (minutes)")
plt.tight_layout()
plt.savefig("avg_movie_duration_over_years.png")
plt.show()


# Most Frequent Directors or Cast Members


top_directors = data['director'].value_counts().head(10)
plt.figure(figsize=(10,6))
top_directors.plot(kind='barh', color='teal')
plt.title("Top 10 Most Frequent Directors")
plt.xlabel("Number of Titles")
plt.tight_layout()
plt.savefig("top_directors.png")
plt.show()


# Content Added by Day of Week


data["day_of_week"] = data["date_added"].dt.day_name()
dow_counts = data["day_of_week"].value_counts()

plt.figure(figsize=(8,6))
dow_counts.plot(kind="bar", color="orchid")
plt.title("Content Added by Day of Week")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("day_of_week.png")
plt.show()




# Growth of Netflix Catalog Over Time


data['year_added'] = data['date_added'].dt.year
growth = data.groupby('year_added').size()

plt.figure(figsize=(10,6))
growth.plot(marker='o')
plt.title("Total Netflix Titles Over the Years")
plt.xlabel("Year Added")
plt.ylabel("Total Titles")
plt.tight_layout()
plt.savefig("catalog_growth.png")
plt.show()



# Content Type by Rating (Grouped Bar Plot)


rating_by_type = data.groupby(["rating", "type"]).size().unstack(fill_value=0)
rating_by_type.plot(kind="bar", figsize=(10,6), color=["#ff9999", "#66b3ff"])
plt.title("Rating Distribution by Content Type")
plt.xlabel("Rating")
plt.ylabel("Number of Titles")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("rating_by_type.png")
plt.show()
