# Sosial Medianın Tələbələrin Akademik Fəaliyyətinə Təsiri

[English](README-EN.md) | [Azərbaycanca](README-AZ.md)

Bu layihənin məqsədi sosial media istifadəsi ilə tələbələrin akademik göstəriciləri arasındakı əlaqəni maşın öyrənməsi metodlarından istifadə etməklə araşdırmaqdır. Tədqiqat iki fərqli sorğu əsasında toplanmış məlumatlar üzərində aparılır.

## Məlumat mənbələri

Layihədə istifadə olunan hər iki məlumat toplusu tələbələr arasında keçirilmiş sorğular əsasında hazırlanıb. Sorğuların sualları və araşdırdıqları göstəricilər fərqli olduğundan, hər bir məlumat toplusu ayrıca təhlil ediləcək, daha sonra əldə olunan nəticələr müqayisə olunacaq.

Orijinal fayllar `data/raw/` qovluğunda saxlanılır və layihə boyunca dəyişdirilmir.

### 1. Dhaka tələbə məhsuldarlığı sorğusu (`data/raw/dhaka_productivity_survey/`)

| | |
|---|---|
| Mənbə | Mendeley Data, DOI: 10.17632/zv45t3hx2r.1 |
| Məlumat faylı | `Social_Media_Impact_OnStudents.csv` — 1501 sətir, 19 sütun |
| Əlavə sənədlər | `Description of Variable .docx`, `Questionaries.docx` |
| Əhatə dairəsi | Banqladeşin Dhaka şəhərində yaşayan tələbələr |
| Məlumatların məzmunu | Sosial mediada keçirilən vaxt, dərs zamanı sosial media istifadəsi, diqqətin yayınması, işlərin təxirə salınması, bildirişlər və eyni anda bir neçə işlə məşğul olmaq kimi vərdişlər |
| Araşdırılan göstəricilər | `AcademicImpact` və `ProductivityImpact` — tələbələrin sosial medianın akademik fəaliyyətlərinə və məhsuldarlıqlarına təsiri barədə şəxsi qiymətləndirmələri |

**Məlumatlarda aşkar edilmiş problemlər:**

- 1501 qeyddən yalnız 369-u fərqlidir. Başqa sözlə, qeydlərin təxminən 75%-i təkrarlanır. Təkrar qeydlər nəzərə alınmadan model qurulduqda nəticələr olduğundan daha yaxşı görünə bilər. Məsələn, məlumatlar təsadüfi şəkildə təlim və test qruplarına bölündükdə dəqiqlik təxminən 98%, təkrar qeydlər eyni qrupda saxlanıldıqda isə təxminən 53% olur.
- Bəzi məlumatlarda artıq boşluqlar var (məsələn, `Male `). Bundan əlavə, 6 qeyddə cavab əvəzinə sualın mətni yerləşdirilib, 3 boş dəyər mövcuddur.
- Bəzi sütunların adları dəyişənlərin izah olunduğu sənəddəki adlarla uyğun gəlmir.
- Sorğuda tələbələrin real GPA göstəriciləri yoxdur. Yalnız sosial medianın onlara təsiri barədə şəxsi fikirləri qeydə alınıb.

### 2. ODDEA GPA sorğusu (`data/raw/oddea_gpa_survey/`)

| | |
|---|---|
| Mənbə | ODDEA layihəsi (HORIZON-MSCA-2021-SE-01-01, ID: 101086381) |
| Məlumat faylı | `Data_.xlsx` — 158 sətir, 56 sütun (`Form Responses 1` vərəqi) |
| Əlavə sənəd | `Questionnaire.pdf` |
| Əhatə dairəsi | Beynəlxalq Biznes ixtisası üzrə təhsil alan tələbələr |
| Məlumatların məzmunu | İstifadə olunan sosial media platformaları, gündəlik istifadə müddəti, sosial mediadan istifadə edilən vaxt aralıqları, cihazlar, təhsil ili, yaş və cins |
| Araşdırılan göstərici | `Latest GPA` — tələbələrin son GPA nəticələri üç kateqoriyaya bölünüb: 3.50-dən yuxarı, 3.00–3.50 və 3.00-dan aşağı |

**Məlumatlarda aşkar edilmiş problemlər:**

- Məlumat toplusu cəmi 158 iştirakçını əhatə edir və yalnız bir ixtisas üzrə toplanıb. İştirakçıların 124-ü Myanmadan olduğu üçün nəticələri bütün tələbələrə şamil etmək düzgün olmaz.
- Bəzi sütunlarda bütün qeydlər eyni dəyərə malikdir (məsələn, `Consent` və `Major`). Bu sütunlar təhlil üçün əlavə informasiya daşımır.
- Bir neçə seçim etməyə imkan verən suallar həm mətn, həm də ayrı-ayrı sütunlar şəklində təqdim olunub. Buna görə məlumatlarda təkrarlanma mövcuddur.
- Ölkə adlarından biri boşluq fərqinə görə iki fərqli dəyər kimi qeydə alınıb.

**Qeyd:** Bu məlumat toplusunun ictimai istifadəyə açıq olması və lisenziya şərtləri hələ dəqiqləşdirilməlidir.

## Layihənin icra mərhələləri

Layihə aşağıdakı mərhələlər üzrə həyata keçiriləcək:

### 1. Məlumatların təmizlənməsi

Hər iki məlumat toplusu ayrıca yoxlanılacaq və təmizlənəcək. Artıq boşluqlar aradan qaldırılacaq, səhv qeydlər düzəldiləcək, çatışmayan dəyərlər və təkrarlanan sətirlər emal ediləcək.

Təmizlənmiş məlumatlar `data/interim/`, modellərin qurulması üçün hazırlanmış məlumatlar isə `data/processed/` qovluğunda saxlanılacaq.

### 2. İlkin məlumat təhlili (EDA)

Məlumatların ümumi xüsusiyyətləri araşdırılacaq. Göstəricilərin paylanması, dəyişənlər arasındakı əlaqələr və sosial media istifadə vərdişləri ilə akademik nəticələr arasındakı statistik əlaqələr təhlil ediləcək.

### 3. Maşın öyrənməsi modellərinin qurulması

Hər məlumat toplusu üçün ayrıca proqnozlaşdırma modeli hazırlanacaq:

- Dhaka sorğusu üzrə `AcademicImpact` göstəricisi;
- ODDEA sorğusu üzrə GPA kateqoriyası.

Nəticələri müqayisə etmək üçün ilkin baza modeli (Baseline), Logistic Regression, Random Forest və Gradient Boosting alqoritmlərindən istifadə olunacaq.

Modellərin qiymətləndirilməsi zamanı məlumat sızmasının (Data Leakage) qarşısı alınacaq. Təkrar qeydlər nəzərə alınacaq, ODDEA məlumat toplusunun kiçik olması səbəbindən isə təbəqələşdirilmiş çarpaz yoxlamadan (Stratified Cross-Validation) istifadə ediləcək.

### 4. Model nəticələrinin izahı

Modellərin hansı göstəricilərə daha çox əhəmiyyət verdiyini müəyyən etmək üçün Feature Importance və SHAP metodlarından istifadə olunacaq. Bununla sosial media istifadə vərdişlərindən hansılarının proqnoz nəticələrinə daha çox təsir etdiyi araşdırılacaq.

### 5. Nəticələrin müqayisəsi

Hər iki məlumat toplusundan əldə olunan nəticələr müqayisə ediləcək. Araşdırmanın əsas nəticələri, müşahidə olunan əlaqələr və məlumat mənbələrinin məhdudiyyətləri ümumiləşdiriləcək.

## Tədqiqatın məhdudiyyətləri

- Məlumatlar tələbələrin öz cavabları əsasında toplanıb. Buna görə cavabların tam dəqiq olmaması mümkündür.
- Aşkar edilən statistik əlaqələr səbəb-nəticə əlaqəsini sübut etmir. Yəni sosial media istifadəsinin birbaşa akademik nəticələrə səbəb olduğunu bu məlumatlar əsasında demək olmaz.
- Dhaka sorğusu tələbələrin sosial medianın təsiri barədə şəxsi fikirlərini, ODDEA sorğusu isə GPA göstəricilərini əhatə edir. Fərqli göstəricilər ölçüldüyü üçün bu iki məlumat toplusunun nəticələrini birbaşa müqayisə etmək mümkün deyil.
- ODDEA məlumat toplusunun iştirakçı sayı və təmsil etdiyi ixtisaslar məhduddur. Buna görə əldə olunan nəticələr ümumiləşdirilərkən ehtiyatlı olmaq lazımdır.

## Layihənin qovluq strukturu

```text
data/
├── raw/          Orijinal məlumat faylları
│   ├── dhaka_productivity_survey/
│   └── oddea_gpa_survey/
├── interim/      Təmizlənmiş məlumatlar
└── processed/    Modelləşdirmə üçün hazırlanmış məlumatlar
```