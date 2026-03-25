-- ============================================================
-- Texas Traffic Crash Severity Analysis
-- Data Cleaning & Preparation Queries (NHTSA FARS 2021-2023)
-- ============================================================

-- 1. Join accident and vehicle tables on case identifier
SELECT
    v.YR_ST_CASE,
    v.VEH_NO,
    v.MAKENAME,
    v.VPICMODELNAME,
    v.MOD_YEAR,
    v.BODY_TYPNAME,
    v.DEATHS,
    v.TRAV_SP,
    a.PERNOTMVIT,
    a.VE_TOTAL,
    a.PERMVIT,
    a.COUNTY,
    a.CITY,
    a.MONTH,
    a.DAY,
    a.DAY_WEEK,
    a.YEAR,
    a.HOUR,
    a.MINUTE,
    a.ROUTE,
    a.RUR_URB,
    a.FUNC_SYS,
    a.RD_OWNER,
    a.SP_JUR,
    a.LATITUDE,
    a.LONGITUD,
    a.HARM_EV,
    a.MAN_COLL,
    a.RELJCT2,
    a.TYP_INT,
    a.REL_ROAD,
    a.WRK_ZONE,
    a.LGT_COND,
    a.WEATHER,
    a.SCH_BUS,
    a.FATALS
FROM vehicle v
INNER JOIN accident a
    ON v.YR_ST_CASE = a.YR_ST_CASE;


-- 2. Consolidate vehicle body types into general categories
SELECT
    CASE
        WHEN BODY_TYPNAME LIKE '%sedan%'
          OR BODY_TYPNAME LIKE '%hardtop%'        THEN 'Sedan'
        WHEN BODY_TYPNAME LIKE '%hatchback%'
          OR BODY_TYPNAME LIKE '%liftback%'       THEN 'Hatchback'
        WHEN BODY_TYPNAME LIKE '%Convertible%'
          OR BODY_TYPNAME LIKE '%coupe%'          THEN 'Coupe/Convertible'
        WHEN BODY_TYPNAME LIKE '%Station Wagon%'  THEN 'Station Wagon'
        WHEN BODY_TYPNAME LIKE '%Compact Utility%'
          OR BODY_TYPNAME LIKE '%Large utility%'  THEN 'SUV'
        WHEN BODY_TYPNAME LIKE '%Pickup%'         THEN 'Pickup Truck'
        WHEN BODY_TYPNAME LIKE '%Minivan%'
          OR BODY_TYPNAME LIKE '%Van%'            THEN 'Van/Minivan'
        WHEN BODY_TYPNAME LIKE '%Motorcycle%'     THEN 'Motorcycle'
        WHEN BODY_TYPNAME LIKE '%Truck-tractor%'
          OR BODY_TYPNAME LIKE '%straight truck%' THEN 'Commercial Truck'
        WHEN BODY_TYPNAME LIKE '%Bus%'            THEN 'Bus'
        ELSE 'Other'
    END AS body_class,
    COUNT(*) AS vehicle_count,
    SUM(DEATHS) AS total_deaths,
    ROUND(AVG(DEATHS), 3) AS avg_deaths
FROM crash_data
GROUP BY body_class
ORDER BY total_deaths DESC;


-- 3. Tag luxury vs non-luxury vehicles
SELECT *,
    CASE
        WHEN MAKENAME IN (
            'BMW', 'Mercedes-Benz', 'Lexus', 'Acura', 'Infiniti',
            'Jaguar', 'Audi', 'Porsche', 'Land Rover', 'Cadillac',
            'Lincoln', 'Volvo', 'Genesis', 'Maserati', 'Alfa Romeo'
        ) THEN 'Luxury'
        ELSE 'Non-Luxury'
    END AS Luxury_Flag
FROM crash_data;


-- 4. Build injury severity target variable (3-class)
SELECT *,
    CASE
        WHEN DEATHS > 0 THEN 'Fatal Injury'
        WHEN DEATHS = 0 AND PERNOTMVIT > 0 THEN 'Injury'
        ELSE 'No Injury'
    END AS INJ_SEVERITY
FROM crash_data;


-- 5. Null audit: check missing values per column
SELECT
    'WEATHER' AS column_name,
    COUNT(*) - COUNT(WEATHER) AS null_count,
    ROUND((COUNT(*) - COUNT(WEATHER)) * 100.0 / COUNT(*), 2) AS null_pct
FROM crash_data
UNION ALL
SELECT
    'LGT_COND',
    COUNT(*) - COUNT(LGT_COND),
    ROUND((COUNT(*) - COUNT(LGT_COND)) * 100.0 / COUNT(*), 2)
FROM crash_data
UNION ALL
SELECT
    'FUNC_SYS',
    COUNT(*) - COUNT(FUNC_SYS),
    ROUND((COUNT(*) - COUNT(FUNC_SYS)) * 100.0 / COUNT(*), 2)
FROM crash_data
UNION ALL
SELECT
    'TRAV_SP',
    COUNT(*) - COUNT(TRAV_SP),
    ROUND((COUNT(*) - COUNT(TRAV_SP)) * 100.0 / COUNT(*), 2)
FROM crash_data
ORDER BY null_pct DESC;


-- 6. Crash distribution by time and location
SELECT
    YEAR,
    MONTH,
    CASE WHEN RUR_URB = 1.0 THEN 'Rural' ELSE 'Urban' END AS area_type,
    COUNT(DISTINCT YR_ST_CASE) AS crash_count,
    SUM(FATALS) AS total_fatalities,
    ROUND(AVG(FATALS), 3) AS avg_fatalities_per_crash
FROM crash_data
GROUP BY YEAR, MONTH, area_type
ORDER BY YEAR, MONTH;


-- 7. Weather and lighting condition severity profile
SELECT
    WEATHER,
    LGT_COND,
    COUNT(*) AS record_count,
    SUM(CASE WHEN DEATHS > 0 THEN 1 ELSE 0 END) AS fatal_count,
    ROUND(SUM(CASE WHEN DEATHS > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 2) AS fatality_rate_pct
FROM crash_data
GROUP BY WEATHER, LGT_COND
HAVING COUNT(*) >= 10
ORDER BY fatality_rate_pct DESC;


-- 8. Vehicle body class vs injury severity contingency table
SELECT
    body_class,
    SUM(CASE WHEN INJ_SEVERITY = 'Fatal Injury' THEN 1 ELSE 0 END) AS fatal,
    SUM(CASE WHEN INJ_SEVERITY = 'Injury' THEN 1 ELSE 0 END) AS injury,
    SUM(CASE WHEN INJ_SEVERITY = 'No Injury' THEN 1 ELSE 0 END) AS no_injury,
    COUNT(*) AS total
FROM (
    SELECT *,
        CASE
            WHEN BODY_TYPNAME LIKE '%sedan%' OR BODY_TYPNAME LIKE '%hardtop%' THEN 'Sedan'
            WHEN BODY_TYPNAME LIKE '%hatchback%' THEN 'Hatchback'
            WHEN BODY_TYPNAME LIKE '%coupe%' OR BODY_TYPNAME LIKE '%Convertible%' THEN 'Coupe/Convertible'
            WHEN BODY_TYPNAME LIKE '%Compact Utility%' OR BODY_TYPNAME LIKE '%Large utility%' THEN 'SUV'
            WHEN BODY_TYPNAME LIKE '%Pickup%' THEN 'Pickup Truck'
            WHEN BODY_TYPNAME LIKE '%Motorcycle%' THEN 'Motorcycle'
            WHEN BODY_TYPNAME LIKE '%Truck-tractor%' OR BODY_TYPNAME LIKE '%straight truck%' THEN 'Commercial Truck'
            ELSE 'Other'
        END AS body_class,
        CASE
            WHEN DEATHS > 0 THEN 'Fatal Injury'
            WHEN DEATHS = 0 AND PERNOTMVIT > 0 THEN 'Injury'
            ELSE 'No Injury'
        END AS INJ_SEVERITY
    FROM crash_data
) sub
GROUP BY body_class
ORDER BY fatal DESC;
