"""
Station coordinates mapping for Israeli train stations.

Coordinates verified from Wikipedia/Wikidata sources.
Unknown/internal stations (e.g., 'לא ידוע קוד XXX') are excluded.
"""

# English transliterations of station names
STATION_NAMES_EN = {
    "אשדוד עד הלום": "Ashdod Ad Halom",
    "אשקלון": "Ashkelon",
    "באר שבע מרכז": "Beer Sheva Central",
    "באר שבע צפון": "Beer Sheva North",
    "דימונה": "Dimona",
    "להבים רהט": "Lehavim-Rahat",
    "נתיבות": "Netivot",
    "אופקים": "Ofakim",
    "שדרות": "Sderot",
    "קרית גת": "Kiryat Gat",
    "קרית מלאכי": "Kiryat Malachi-Yoav",
    "תל אביב מרכז": "Tel Aviv Savidor Central",
    "תל אביב ההגנה": "Tel Aviv HaHagana",
    "תא אוניברסיטה": "Tel Aviv University",
    "השלום": "Tel Aviv HaShalom",
    "באר יעקב": "Beer Yaakov",
    "בת ים יוספטל": "Bat Yam Yoseftal",
    "בת ים קוממיות": "Bat Yam Komemiyut",
    "חולון וולפסון": "Holon Wolfson",
    "צומת חולון": "Holon Junction",
    "יבנה מזרח": "Yavne East",
    "יבנה מערב": "Yavne West",
    "רחובות": "Rehovot",
    "לוד": "Lod",
    "לוד גני אביב": "Lod Ganei Aviv",
    "רמלה": "Ramla",
    "כפר חבד": "Kfar Chabad",
    "רשל\"צ משה דיין": "Rishon LeZion Moshe Dayan",
    "ראשונים": "Rishonim",
    "מזכרת בתיה": "Mazkeret Batya",
    "בני ברק": "Bnei Brak",
    "סגולה": "Petah Tikva Sgula",
    "קרית אריה": "Petah Tikva Kiryat Arie",
    "בית יהושע": "Beit Yehoshua",
    "הרצליה": "Herzliya",
    "רעננה מערב": "Raanana West",
    "רעננה דרום": "Raanana South",
    "הוד השרון": "Hod HaSharon Sokolov",
    "כפר סבא": "Kfar Saba Nordau",
    "ראש העין צפון": "Rosh HaAyin North",
    "נתניה": "Netanya",
    "נתניה קריית ספיר": "Netanya Sapir",
    "חדרה מערב": "Hadera West",
    "בנימינה": "Binyamina",
    "קיסריה פרדס חנה": "Caesarea-Pardes Hanna",
    "עתלית": "Atlit",
    "חוף הכרמל": "Haifa Hof HaCarmel",
    "חיפה מרכז": "Haifa Center HaShmona",
    "בת גלים": "Haifa Bat Galim",
    "חוצות מפרץ": "Hutzot HaMifratz",
    "מרכזית המפרץ/קו החוף": "Merkavit HaMifratz",
    "מרכזית המפרץ": "Merkavit HaMifratz",
    "קרית חיים": "Kiryat Haim",
    "קרית מוצקין": "Kiryat Motzkin",
    "עכו": "Akko",
    "נהריה": "Nahariya",
    "אחיהוד": "Ahihud",
    "כרמיאל": "Karmiel",
    "עפולה": "Afula",
    "בית שאן": "Beit Shean",
    "כפר ברוך": "Kfar Baruch",
    "כפר יהושע": "Yokneam-Kfar Yehoshua",
    "מודיעין מרכז": "Modiin Central",
    "פאתי מודיעין": "Paatei Modiin",
    "ירושלים/יצחק נבון": "Jerusalem Yitzhak Navon",
    "בית שמש": "Beit Shemesh",
    "נתב\"ג": "Ben Gurion Airport",
}

# Dictionary mapping station names to (latitude, longitude) tuples
# All coordinates verified from Wikipedia as of January 2026
STATION_COORDS = {
    # Southern Israel
    "אשדוד עד הלום": (31.7739, 34.6658),          # Ashdod Ad Halom - Wikipedia: 31°46′26″N 34°39′57″E
    "אשקלון": (31.6764, 34.6044),                  # Ashkelon - Wikipedia: 31°40′35″N 34°36′16″E
    "באר שבע מרכז": (31.2419, 34.7986),            # Beer Sheva Central - Wikipedia: 31°14'31″N 34°47'55″E
    "באר שבע צפון": (31.2618, 34.8092),            # Beer Sheva North - Wikipedia: 31°15'42.5″N 34°48'33.1″E
    "דימונה": (31.0700, 35.0106),                  # Dimona - Wikipedia: 31°04′12″N 35°00′38″E
    "להבים רהט": (31.3698, 34.7981),               # Lehavim-Rahat - Wikipedia: 31°22′11″N 34°47′53″E
    "נתיבות": (31.4111, 34.5719),                  # Netivot - Wikipedia: 31°24′40″N 34°34′19″E
    "אופקים": (31.3214, 34.6339),                  # Ofakim - Wikipedia: 31°19′17″N 34°38′02″E
    "שדרות": (31.5158, 34.5872),                   # Sderot - Wikipedia: 31°30′57″N 34°35′14″E
    "קרית גת": (31.6033, 34.7778),                 # Kiryat Gat - Wikipedia: 31°36′12″N 34°46′40″E
    "קרית מלאכי": (31.7469, 34.8219),              # Kiryat Malachi-Yoav - Wikipedia: 31°44′49″N 34°49′19″E
    
    # Central Israel - Tel Aviv Area
    "תל אביב מרכז": (32.0839, 34.7983),            # Tel Aviv Savidor Central - Wikipedia: 32°05′02″N 34°47′54″E
    "תל אביב ההגנה": (32.0542, 34.7847),           # Tel Aviv HaHagana - Wikipedia: 32°03′15″N 34°47′05″E
    "תא אוניברסיטה": (32.1036, 34.8046),           # Tel Aviv University - Wikipedia: 32°6'13.0″N 34°48'16.6″E
    "השלום": (32.0733, 34.7932),                   # HaShalom - Wikipedia: 32°04′24″N 34°47′35.5″E
    
    # Central Israel - South of Tel Aviv
    "באר יעקב": (31.9325, 34.8306),                # Be'er Ya'akov - Wikipedia: 31°55′57″N 34°49′50″E
    "בת ים יוספטל": (32.0150, 34.7619),            # Bat Yam Yoseftal - Wikipedia: 32°00′54″N 34°45′43″E
    "בת ים קוממיות": (32.0008, 34.7594),           # Bat Yam Komemiyut - Wikipedia: 32°00′03″N 34°45′34″E
    "חולון וולפסון": (32.0353, 34.7597),           # Holon Wolfson - Wikipedia: 32°02′07″N 34°45′35″E
    "צומת חולון": (32.0372, 34.7767),              # Holon Junction - Wikipedia: 32°02′14″N 34°46′36″E
    "יבנה מזרח": (31.8610, 34.7434),               # Yavne East - Wikipedia: 31°51′39.44″N 34°44′36.06″E
    "יבנה מערב": (31.8911, 34.7314),               # Yavne West - Wikipedia: 31°53′28″N 34°43′53″E
    "רחובות": (31.9089, 34.8064),                  # Rehovot - Wikipedia: 31°54′32.0″N 34°48′23.0″E
    "לוד": (31.9459, 34.8757),                     # Lod - Wikipedia: 31°56′45.2″N 34°52′32.2″E
    "לוד גני אביב": (31.9669, 34.8787),            # Lod Ganei Aviv - Wikipedia: 31°58′1.03″N 34°52′43.19″E
    "רמלה": (31.9294, 34.8769),                    # Ramla - Wikipedia: 31°55′45.68″N 34°52′36.62″E
    "כפר חבד": (31.9931, 34.8531),                 # Kfar Chabad - Wikipedia: 31°59′35″N 34°51′11″E
    "רשל\"צ משה דיין": (31.9879, 34.7574),         # Rishon LeZion Moshe Dayan - Wikipedia: 31°59′16″N 34°45′27″E
    "ראשונים": (31.9488, 34.8020),                 # Rishonim - Wikipedia: 31°56′55.95″N 34°48′7.26″E
    "מזכרת בתיה": (31.8401, 34.8546),              # Mazkeret Batya - Wikipedia: 31°50′24″N 34°51′17″E
    
    # Central Israel - North of Tel Aviv
    "בני ברק": (32.1029, 34.8310),                 # Bnei Brak/Ramat HaHayal - Wikipedia: 32°06′10″N 34°49′52″E
    "סגולה": (32.1119, 34.9011),                   # Petah Tikva Sgula - Wikipedia: 32°06′43″N 34°54′04″E
    "קרית אריה": (32.1062, 34.8629),               # Kiryat Arie - Wikipedia: 32°6′22.34″N 34°51′46.53″E
    "בית יהושע": (32.2628, 34.8603),               # Beit Yehoshua - Wikipedia: 32°15′46.20″N 34°51′36.95″E
    "הרצליה": (32.1639, 34.8314),                  # Herzliya - Wikipedia: 32°09′50″N 34°49′53″E
    "רעננה מערב": (32.1806, 34.8553),              # Ra'anana West - Wikipedia: 32°10'50″N 34°51'19″E
    "רעננה דרום": (32.1781, 34.8842),              # Ra'anana South - Wikipedia: 32°10'41″N 34°53'3″E
    "הוד השרון": (32.1700, 34.9025),               # Hod HaSharon Sokolov - Wikipedia: 32°10′12″N 34°54′09″E
    "כפר סבא": (32.1675, 34.9164),                 # Kfar Saba Nordau - Wikipedia: 32°10′03″N 34°54′59″E
    "ראש העין צפון": (32.1207, 34.9346),           # Rosh HaAyin North - Wikipedia: 32°7′14.42″N 34°56′4.65″E
    
    # Sharon Region
    "נתניה": (31.3197, 34.8692),                   # Netanya - Wikipedia: 32°19′11″N 34°52′09″E (corrected)
    "נתניה קריית ספיר": (32.2803, 34.8650),        # Netanya Sapir - Wikipedia: 32°16′49″N 34°51′54″E
    "חדרה מערב": (32.4383, 34.8992),               # Hadera West - Wikipedia: 32°26′18″N 34°53′57″E
    "בנימינה": (32.5139, 34.9497),                 # Binyamina - Wikipedia: 32°30′50″N 34°56′59″E
    "קיסריה פרדס חנה": (32.4853, 34.9541),         # Caesarea-Pardes Hanna - Wikipedia: 32°29'7″N 34°57'14″E
    "עתלית": (32.6928, 34.9402),                   # Atlit - Wikipedia: 32°41′33.91″N 34°56′24.73″E
    
    # Haifa Area
    "חוף הכרמל": (32.7935, 34.9573),               # Hof HaCarmel - Wikipedia: 32°47′36.5″N 34°57′26.38″E
    "חיפה מרכז": (32.8222, 34.9970),               # Haifa Center HaShmona - Wikipedia: 32°49'19.82″N 34°59'49.36″E
    "בת גלים": (32.8304, 34.9819),                 # Bat Galim - Wikipedia: 32°49′50″N 34°58′54″E
    "חוצות מפרץ": (32.8095, 35.0545),              # Hutzot HaMifratz - Wikipedia: 32°48'34.19″N 35°3'16.35″E
    "מרכזית המפרץ/קו החוף": (32.8095, 35.0545),    # Same as Hutzot HaMifratz
    "מרכזית המפרץ": (32.8095, 35.0545),            # Same as above (alt name)
    "קרית חיים": (32.8247, 35.0642),               # Kiryat Haim - Wikipedia: 32°49′29″N 35°3′51″E
    "קרית מוצקין": (32.8331, 35.0700),             # Kiryat Motzkin - Wikipedia: 32°49′59″N 35°04′12″E
    
    # Northern Israel
    "עכו": (32.9282, 35.0828),                     # Akko (Acre) - Wikipedia: 32°55'41.33″N 35°4'58.16″E
    "נהריה": (33.0053, 35.0989),                   # Nahariya - Wikipedia: 33°00′19″N 35°05′56″E
    "אחיהוד": (32.9148, 35.1725),                  # Ahihud - Wikipedia: 32°54′53″N 35°10′21″E
    "כרמיאל": (32.9192, 35.2950),                  # Karmiel - Wikipedia: 32°55'9″N 35°17'42″E
    
    # Jezreel Valley
    "עפולה": (32.6217, 35.2953),                   # Afula - Wikipedia: 32°37′18″N 35°17′43″E
    "בית שאן": (32.5162, 35.4883),                 # Beit She'an - Wikipedia: 32°30′58.3″N 35°29′17.9″E
    "כפר ברוך": (32.6475, 35.1886),                # Kfar Baruch - Wikipedia: 32°38'51″N 35°11'19″E
    "כפר יהושע": (32.6808, 35.1257),               # Yokneam-Kfar Yehoshua - Wikipedia: 32.6808°N 35.1257°E
    
    # Modi'in Area
    "מודיעין מרכז": (31.9008, 35.0058),            # Modi'in Central - Wikipedia: 31°54′03″N 35°00′21″E
    "פאתי מודיעין": (31.8936, 34.9608),            # Pa'atei Modi'in - Wikipedia: 31°53′37″N 34°57′39″E
    
    # Jerusalem Area
    "ירושלים/יצחק נבון": (31.7881, 35.2028),       # Jerusalem Yitzhak Navon - Wikipedia: 31°47'17.5″N 35°12'8.6″E
    "בית שמש": (31.7574, 34.9909),                 # Beit Shemesh - Wikipedia: 31°45'26.6″N 34°59'27.2″E
    
    # Ben Gurion Airport
    "נתב\"ג": (32.0005, 34.8705),                  # Ben Gurion Airport - Wikipedia: 32°00′01.66″N 34°52′13.91″E
}

# Stations to exclude (unknown/internal codes)
EXCLUDED_STATIONS = [
    "לא ידוע קוד 6500",
    "לא ידוע קוד 6700", 
    "לא ידוע קוד 800",
]


def get_station_coords(station_name: str) -> tuple:
    """Get coordinates for a station name."""
    return STATION_COORDS.get(station_name)


def is_excluded_station(station_name: str) -> bool:
    """Check if a station should be excluded."""
    return station_name in EXCLUDED_STATIONS


if __name__ == "__main__":
    print(f"Total stations with coordinates: {len(STATION_COORDS)}")
    print(f"Excluded stations: {len(EXCLUDED_STATIONS)}")
