(() => {
  "use strict";

  const languages = {
    zh: {name:"简体中文", short:"简中", tag:"zh-CN"},
    en: {name:"English", short:"EN", tag:"en"},
    ko: {name:"한국어", short:"한국어", tag:"ko"},
    es: {name:"Español", short:"ES", tag:"es"},
    ar: {name:"العربية", short:"العربية", tag:"ar", dir:"rtl"},
    vi: {name:"Tiếng Việt", short:"VI", tag:"vi"},
    ja: {name:"日本語", short:"日本語", tag:"ja"},
    th: {name:"ไทย", short:"ไทย", tag:"th"},
    he: {name:"עברית", short:"עברית", tag:"he", dir:"rtl"}
  };

  // One line per interface string. Columns follow the language order above.
  const strings = {
    channels: ["官方渠道与社区","Official channels & communities","공식 채널 및 커뮤니티","Canales oficiales y comunidades","القنوات الرسمية والمجتمعات","Kênh chính thức và cộng đồng","公式チャンネルとコミュニティ","ช่องทางทางการและชุมชน","ערוצים רשמיים וקהילות"],
    channelNav: ["渠道与社区","Channels","채널·커뮤니티","Canales","القنوات","Các kênh","チャンネル","ช่องทางต่าง ๆ","ערוצים וקהילות"],
    companyProducts: ["公司与产品","Company & products","기업 및 제품","Empresa y productos","الشركة والمنتجات","Công ty và sản phẩm","企業・製品情報","บริษัทและผลิตภัณฑ์","החברה והמוצרים"],
    socialAccounts: ["社交账号","Social accounts","소셜 미디어","Redes sociales","حسابات التواصل","Mạng xã hội","SNS アカウント","บัญชีโซเชียล","רשתות חברתיות"],
    investorCommunities: ["投资者社区","Investor communities","투자자 커뮤니티","Comunidades de inversión","مجتمعات المستثمرين","Cộng đồng nhà đầu tư","投資家コミュニティ","ชุมชนนักลงทุน","קהילות משקיעים"],
    companySite: ["XMax 官网","XMax website","XMax 공식 사이트","Sitio web de XMax","موقع XMax الرسمي","Trang web XMax","XMax 公式サイト","เว็บไซต์ XMax","אתר XMax"],
    investorRelations: ["投资者关系","Investor relations","투자자 관계","Relación con inversores","علاقات المستثمرين","Quan hệ nhà đầu tư","IR 情報","นักลงทุนสัมพันธ์","קשרי משקיעים"],
    aiSite: ["XMax AI 官网","XMax AI website","XMax AI 공식 사이트","Sitio web de XMax AI","موقع XMax AI الرسمي","Trang web XMax AI","XMax AI 公式サイト","เว็บไซต์ XMax AI","אתר XMax AI"],
    aiProduct: ["XMax AI 产品","XMax AI products","XMax AI 제품","Productos de XMax AI","منتجات XMax AI","Sản phẩm XMax AI","XMax AI 製品","ผลิตภัณฑ์ XMax AI","מוצרי XMax AI"],
    futuAccount: ["富途牛牛","Futu NiuNiu","Futu NiuNiu","Futu NiuNiu","Futu NiuNiu","Futu NiuNiu","富途牛牛","Futu NiuNiu","Futu NiuNiu"],
    tigerAccount: ["老虎证券","Tiger Brokers","Tiger Brokers","Tiger Brokers","Tiger Brokers","Tiger Brokers","Tiger Brokers","Tiger Brokers","Tiger Brokers"],
    hstongAccount: ["华盛通","HSTong","HSTong","HSTong","HSTong","HSTong","華盛通","HSTong","HSTong"],
    retry: ["重新加载","Reload","다시 불러오기","Volver a cargar","إعادة التحميل","Tải lại","再読み込み","โหลดใหม่","טעינה מחדש"],
    playerError: ["影片未能载入","The film could not be loaded","영상을 불러올 수 없습니다","No se pudo cargar el vídeo","تعذّر تحميل الفيديو","Không tải được phim","動画を読み込めませんでした","โหลดวิดีโอไม่สำเร็จ","טעינת הסרט נכשלה"],
    libraryKicker: ["XMAX RESOURCE LIBRARY","XMAX RESOURCE LIBRARY","XMAX 자료 아카이브","ARCHIVO DE XMAX","أرشيف XMAX","KHO TƯ LIỆU XMAX","XMAX アーカイブ","คลังทรัพยากร XMAX","ארכיון XMAX"],
    featuredKicker: ["FEATURED COLLECTION","FEATURED COLLECTION","추천 컬렉션","SELECCIÓN EDITORIAL","مختارات المكتبة","BỘ SƯU TẬP NỔI BẬT","特集コレクション","คอลเลกชันแนะนำ","בחירת המערכת"],
    archiveKicker: ["RESOURCE INDEX","RESOURCE INDEX","자료 색인","ÍNDICE DE RECURSOS","فهرس الموارد","MỤC LỤC TÀI LIỆU","資料索引","ดัชนีข้อมูล","מפתח משאבים"],
    library: ["资料中心","Resource Library","자료실","Biblioteca","مكتبة الموارد","Thư viện tài liệu","資料ライブラリ","คลังข้อมูล","ספריית משאבים"],
    siteTitle: ["XMAX 资料中心 · XBelievers","XMAX Resource Library · XBelievers","XMAX 자료실 · XBelievers","Biblioteca de XMAX · XBelievers","مكتبة موارد XMAX · XBelievers","Thư viện XMAX · XBelievers","XMAX 資料ライブラリ · XBelievers","คลังข้อมูล XMAX · XBelievers","ספריית המשאבים של XMAX · XBelievers"],
    summary: ["集中浏览 XMAX 的公司文档、专题影片、文章与海报。在线查看，按需下载。","Explore XMAX documents, films, articles and posters. Browse online and download the files you need.","XMAX의 기업 문서, 영상, 기사, 포스터를 한곳에서 보고 필요한 파일을 내려받으세요.","Consulta los documentos, vídeos, artículos y carteles de XMAX y descarga los archivos que necesites.","تصفّح وثائق XMAX وأفلامها ومقالاتها وملصقاتها، ونزّل الملفات التي تحتاجها.","Xem tài liệu doanh nghiệp, video, bài viết và áp phích của XMAX. Tải xuống những tệp bạn cần.","XMAXの企業資料、映像、記事、ポスターを閲覧し、必要なファイルをダウンロードできます。","เปิดดูเอกสารบริษัท วิดีโอ บทความ และโปสเตอร์ของ XMAX ออนไลน์ พร้อมดาวน์โหลดไฟล์ที่ต้องการ","כאן אפשר לעיין במסמכי XMAX, בסרטים, במאמרים ובכרזות ולהוריד את הקבצים הדרושים."],
    skip: ["跳到全部资料","Skip to all resources","전체 자료로 건너뛰기","Ir a todos los recursos","انتقل إلى جميع الموارد","Chuyển đến tất cả tài liệu","すべての資料へ移動","ข้ามไปที่ข้อมูลทั้งหมด","דילוג לכל המשאבים"],
    home: ["资料中心首页","Library home","자료실 홈","Inicio de la biblioteca","الصفحة الرئيسية للمكتبة","Trang chủ thư viện","ライブラリのホーム","หน้าหลักของคลังข้อมูล","דף הבית של הספרייה"],
    mainNav: ["主导航","Main navigation","주 메뉴","Navegación principal","التنقل الرئيسي","Điều hướng chính","メインナビゲーション","เมนูหลัก","ניווט ראשי"],
    featured: ["精选资料","Featured resources","추천 자료","Destacados","موارد مختارة","Tài liệu nổi bật","注目の資料","ข้อมูลแนะนำ","משאבים נבחרים"],
    archive: ["全部资料","All resources","전체 자료","Todos los recursos","جميع الموارد","Tất cả tài liệu","すべての資料","ข้อมูลทั้งหมด","כל המשאבים"],
    intel: ["情报中心","Market intel","시장 정보","Mercados","الأسواق","Tin thị trường","市場情報","ข่าวตลาด","מודיעין שוק"],
    search: ["搜索资料","Search resources","자료 검색","Buscar recursos","ابحث في الموارد","Tìm tài liệu","資料を検索","ค้นหาข้อมูล","חיפוש משאבים"],
    browse: ["浏览全部","Browse all","전체 보기","Ver todo","تصفّح الكل","Xem tất cả","すべて見る","ดูทั้งหมด","הצגת הכול"],
    language: ["资料包语言","Library language","자료실 언어","Idioma de la biblioteca","لغة المكتبة","Ngôn ngữ thư viện","ライブラリの言語","ภาษาของคลังข้อมูล","שפת הספרייה"],
    chooseLanguage: ["选择资料包语言","Choose a language","언어 선택","Seleccionar idioma","اختر اللغة","Chọn ngôn ngữ","言語を選択","เลือกภาษา","בחירת שפה"],
    bridgeTitle: ["桥梁：下一个百倍机会","The Bridge · The Next 100× Opportunity","브리지 · 다음 100배의 기회","El puente · La próxima oportunidad de multiplicar por cien","الجسر · الفرصة التالية للنمو مئة ضعف","Cây cầu · Cơ hội tăng trưởng gấp 100 lần tiếp theo","架け橋 ― 次の100倍のチャンス","สะพานสู่โอกาสเติบโต 100 เท่าครั้งต่อไป","הגשר · ההזדמנות הבאה לצמיחה של פי מאה"],
    bridgeLabel: ["《桥梁》中文配音版","The Bridge, Chinese audio","브리지, 중국어 음성","El puente, audio en chino","الجسر، بصوت صيني","Cây cầu, âm thanh tiếng Trung","『架け橋』中国語音声","สะพาน ฉบับเสียงภาษาจีน","הגשר, שמע בסינית"],
    playBridge: ["播放《桥梁》中文配音版","Play The Bridge with Chinese audio","브리지 중국어 음성으로 재생","Reproducir El puente con audio en chino","شغّل فيلم الجسر بصوت صيني","Phát Cây cầu với âm thanh tiếng Trung","『架け橋』を中国語音声で再生","เล่นวิดีโอสะพานฉบับเสียงภาษาจีน","הפעלת הסרט הגשר עם שמע בסינית"],
    replayBridge: ["重新播放《桥梁》中文配音版","Replay The Bridge with Chinese audio","브리지 중국어 음성으로 다시 재생","Volver a reproducir El puente en chino","أعد تشغيل فيلم الجسر بصوت صيني","Phát lại Cây cầu với âm thanh tiếng Trung","『架け橋』を中国語音声でもう一度再生","เล่นวิดีโอสะพานฉบับเสียงภาษาจีนอีกครั้ง","הפעלה חוזרת של הסרט הגשר עם שמע בסינית"],
    englishEdition: ["英文版","English edition","영어판","Versión en inglés","النسخة الإنجليزية","Bản tiếng Anh","英語版","ฉบับภาษาอังกฤษ","גרסה באנגלית"],
    chineseAudio: ["中文配音","Chinese audio","중국어 음성","Audio en chino","صوت صيني","Âm thanh tiếng Trung","中国語音声","เสียงภาษาจีน","שמע בסינית"],
    switch540: ["改播 540p","Switch to 540p","540p로 전환","Cambiar a 540p","التبديل إلى 540p","Chuyển sang 540p","540pに切り替え","เปลี่ยนเป็น 540p","מעבר ל־540p"],
    youtube: ["前往 YouTube 观看","Watch on YouTube","YouTube에서 보기","Ver en YouTube","شاهد على YouTube","Xem trên YouTube","YouTubeで見る","ดูบน YouTube","צפייה ב־YouTube"],
    filmFailed: ["{quality} 影片未能载入。","Couldn’t load the {quality} film.","{quality} 영상을 불러올 수 없습니다.","No se pudo cargar el vídeo en {quality}.","تعذّر تحميل الفيديو بجودة {quality}.","Không thể tải video {quality}.","{quality}の映像を読み込めませんでした。","โหลดวิดีโอ {quality} ไม่สำเร็จ","לא ניתן לטעון את הסרט באיכות {quality}."],
    resourceCategories: ["资料类别","Resource categories","자료 유형","Categorías de recursos","فئات الموارد","Loại tài liệu","資料の種類","ประเภทข้อมูล","קטגוריות משאבים"],
    viewAll: ["查看全部","View all","전체 보기","Ver todo","عرض الكل","Xem tất cả","すべて表示","ดูทั้งหมด","הצגת הכול"],
    searchHint: ["搜索标题、关键词…","Search titles or keywords…","제목이나 키워드 검색…","Buscar títulos o palabras clave…","ابحث بالعنوان أو الكلمة المفتاحية…","Tìm theo tiêu đề, từ khóa…","タイトル、キーワードで検索…","ค้นหาชื่อหรือคำสำคัญ…","חיפוש לפי כותרת או מילת מפתח…"],
    filterCategory: ["按资料类别筛选","Filter by resource type","자료 유형 필터","Filtrar por tipo de recurso","تصفية حسب نوع المورد","Lọc theo loại tài liệu","資料の種類で絞り込み","กรองตามประเภทข้อมูล","סינון לפי סוג המשאב"],
    filterGroup: ["筛选子分类","Filter by subcategory","하위 분류 필터","Filtrar por subcategoría","تصفية حسب الفئة الفرعية","Lọc theo danh mục con","サブカテゴリで絞り込み","กรองตามหมวดหมู่ย่อย","סינון לפי קטגוריית משנה"],
    notion: ["Notion 原始资料包","Original Notion library","Notion 원본 자료실","Biblioteca original en Notion","المكتبة الأصلية على Notion","Thư viện gốc trên Notion","Notionの元の資料集","คลังข้อมูลต้นฉบับใน Notion","הספרייה המקורית ב־Notion"],
    closePreview: ["关闭预览","Close preview","미리보기 닫기","Cerrar vista previa","إغلاق المعاينة","Đóng bản xem trước","プレビューを閉じる","ปิดตัวอย่าง","סגירת התצוגה המקדימה"],
    "cat.video": ["专题影片","Films","기획 영상","Vídeos","الأفلام","Phim chuyên đề","特集映像","วิดีโอพิเศษ","סרטים"],
    "cat.document": ["公司文档","Company documents","기업 문서","Documentos corporativos","وثائق الشركة","Tài liệu doanh nghiệp","企業資料","เอกสารบริษัท","מסמכי החברה"],
    "cat.article": ["精选文章","Articles","추천 기사","Artículos","المقالات","Bài viết","記事","บทความ","מאמרים"],
    "cat.poster": ["海报图库","Poster gallery","포스터 갤러리","Galería de carteles","معرض الملصقات","Bộ sưu tập áp phích","ポスターギャラリー","คลังโปสเตอร์","גלריית כרזות"],
    "cat.guide": ["购股教程","Share purchase guides","주식 매수 가이드","Guías de compra de acciones","أدلة شراء الأسهم","Hướng dẫn mua cổ phiếu","株式購入ガイド","คู่มือการซื้อหุ้น","מדריכים לרכישת מניות"],
    "short.video": ["影片","Films","영상","Vídeos","أفلام","Phim","映像","วิดีโอ","סרטים"],
    "short.document": ["文档","Documents","문서","Documentos","وثائق","Tài liệu","資料","เอกสาร","מסמכים"],
    "short.article": ["文章","Articles","기사","Artículos","مقالات","Bài viết","記事","บทความ","מאמרים"],
    "short.poster": ["海报","Posters","포스터","Carteles","ملصقات","Áp phích","ポスター","โปสเตอร์","כרזות"],
    "short.guide": ["教程","Guides","가이드","Guías","أدلة","Hướng dẫn","ガイド","คู่มือ","מדריכים"],
    "count.video": ["{count} 部影片","Films · {count}","영상 {count}개","Vídeos · {count}","أفلام · {count}","{count} phim","{count}本","{count} วิดีโอ","סרטים · {count}"],
    "count.document": ["{count} 份文档","Files · {count}","문서 {count}개","Archivos · {count}","ملفات · {count}","{count} tệp","{count}件","{count} ไฟล์","קבצים · {count}"],
    "count.article": ["{count} 条索引","Entries · {count}","색인 {count}개","Entradas · {count}","مدخلات · {count}","{count} mục","{count}件","{count} รายการ","רשומות · {count}"],
    "count.poster": ["{count} 张海报","Images · {count}","이미지 {count}장","Imágenes · {count}","صور · {count}","{count} ảnh","{count}点","{count} ภาพ","תמונות · {count}"],
    "count.guide": ["{count} 份教程","Guides · {count}","가이드 {count}개","Guías · {count}","أدلة · {count}","{count} hướng dẫn","{count}件","{count} คู่มือ","מדריכים · {count}"],
    "count.results": ["共 {count} 项","Results · {count}","검색 결과 {count}개","Resultados · {count}","النتائج · {count}","{count} kết quả","{count}件","{count} ผลลัพธ์","תוצאות · {count}"],
    updated: ["Notion 更新于 {date}","Updated on Notion · {date}","Notion 업데이트 · {date}","Actualizado en Notion · {date}","آخر تحديث على Notion · {date}","Cập nhật trên Notion · {date}","Notion更新日 · {date}","อัปเดตใน Notion · {date}","עדכון ב־Notion · {date}"],
    all: ["全部","All","전체","Todo","الكل","Tất cả","すべて","ทั้งหมด","הכול"],
    allGroups: ["全部子分类","All subcategories","모든 하위 분류","Todas las subcategorías","جميع الفئات الفرعية","Tất cả danh mục con","すべてのサブカテゴリ","ทุกหมวดหมู่ย่อย","כל קטגוריות המשנה"],
    posterCollection: ["海报合集","Poster collection","포스터 모음","Colección de carteles","مجموعة الملصقات","Bộ sưu tập áp phích","ポスター集","ชุดโปสเตอร์","אוסף כרזות"],
    spacePosters: ["太空系列海报","Space poster series","우주 포스터 시리즈","Serie de carteles del espacio","سلسلة ملصقات الفضاء","Loạt áp phích vũ trụ","宇宙ポスターシリーズ","ชุดโปสเตอร์อวกาศ","סדרת כרזות החלל"],
    detailed: ["详细版","Full edition","상세판","Edición completa","النسخة الكاملة","Bản đầy đủ","詳細版","ฉบับเต็ม","מהדורה מלאה"],
    download540: ["下载 540p 中文版","Download 540p · Chinese audio","중국어 음성 540p 다운로드","Descargar en 540p con audio en chino","تنزيل 540p بصوت صيني","Tải bản 540p tiếng Trung","中国語音声の540p版をダウンロード","ดาวน์โหลด 540p เสียงภาษาจีน","הורדת גרסת 540p עם שמע בסינית"],
    driveOriginal: ["Google Drive 原片","Original on Google Drive","Google Drive 원본","Original en Google Drive","الفيلم الأصلي على Google Drive","Bản gốc trên Google Drive","Google Driveの原版","ต้นฉบับบน Google Drive","המקור ב־Google Drive"],
    downloadImage: ["下载原图","Download image","원본 이미지 다운로드","Descargar imagen","تنزيل الصورة الأصلية","Tải ảnh gốc","元の画像をダウンロード","ดาวน์โหลดภาพต้นฉบับ","הורדת התמונה המקורית"],
    downloadFile: ["下载原件","Download file","원본 다운로드","Descargar archivo","تنزيل الملف الأصلي","Tải tệp gốc","元のファイルをダウンロード","ดาวน์โหลดไฟล์ต้นฉบับ","הורדת קובץ המקור"],
    openArticle: ["阅读原文","Read original","원문 읽기","Leer el original","اقرأ الأصل","Đọc bản gốc","原文を読む","อ่านต้นฉบับ","קריאת המקור"],
    preview: ["预览","Preview","미리보기","Vista previa","معاينة","Xem trước","プレビュー","ดูตัวอย่าง","תצוגה מקדימה"],
    articleIndex: ["下载文章索引","Download article index","기사 목록 다운로드","Descargar índice de artículos","تنزيل فهرس المقالات","Tải mục lục bài viết","記事の索引をダウンロード","ดาวน์โหลดดัชนีบทความ","הורדת מפתח המאמרים"],
    noResults: ["没有找到匹配的资料","No matching resources","일치하는 자료가 없습니다","No se encontraron recursos","لم يتم العثور على موارد مطابقة","Không tìm thấy tài liệu phù hợp","該当する資料がありません","ไม่พบข้อมูลที่ตรงกัน","לא נמצאו משאבים תואמים"],
    clear: ["清除筛选","Clear filters","필터 초기화","Borrar filtros","مسح عوامل التصفية","Xóa bộ lọc","絞り込みを解除","ล้างตัวกรอง","ניקוי המסננים"],
    previous: ["上一页","Previous","이전","Anterior","السابق","Trước","前へ","ก่อนหน้า","הקודם"],
    next: ["下一页","Next","다음","Siguiente","التالي","Sau","次へ","ถัดไป","הבא"],
    openImage: ["查看原图","View original image","원본 이미지 보기","Ver imagen original","عرض الصورة الأصلية","Xem ảnh gốc","元の画像を表示","ดูภาพต้นฉบับ","הצגת התמונה המקורית"],
    newTab: ["新窗口阅读","Open in new tab","새 탭에서 열기","Abrir en una pestaña nueva","فتح في علامة تبويب جديدة","Mở trong thẻ mới","新しいタブで開く","เปิดในแท็บใหม่","פתיחה בכרטיסייה חדשה"],
    cmdTitle: ["全站资料搜索","Search the library","자료실 통합 검색","Buscar en la biblioteca","البحث في المكتبة","Tìm trong thư viện","ライブラリ内を検索","ค้นหาทั้งคลังข้อมูล","חיפוש בספרייה"],
    cmdInput: ["搜索全部资料","Search all resources","전체 자료 검색","Buscar en todos los recursos","البحث في جميع الموارد","Tìm trong tất cả tài liệu","すべての資料を検索","ค้นหาข้อมูลทั้งหมด","חיפוש בכל המשאבים"],
    cmdPlaceholder: ["搜索标题、关键词或文件格式…","Search by title, keyword or file type…","제목, 키워드, 파일 형식 검색…","Busca por título, palabra clave o formato…","ابحث بالعنوان أو الكلمة المفتاحية أو نوع الملف…","Tìm theo tiêu đề, từ khóa hoặc định dạng…","タイトル、キーワード、ファイル形式で検索…","ค้นหาชื่อ คำสำคัญ หรือประเภทไฟล์…","חיפוש לפי כותרת, מילת מפתח או סוג קובץ…"],
    cmdClose: ["关闭搜索","Close search","검색 닫기","Cerrar búsqueda","إغلاق البحث","Đóng tìm kiếm","検索を閉じる","ปิดการค้นหา","סגירת החיפוש"],
    cmdFilters: ["限定搜索类别","Filter search by category","검색 범주 선택","Filtrar la búsqueda por categoría","تصفية البحث حسب الفئة","Lọc tìm kiếm theo danh mục","検索カテゴリを選択","กรองการค้นหาตามหมวดหมู่","סינון החיפוש לפי קטגוריה"],
    cmdResults: ["资料搜索结果","Search results","검색 결과","Resultados de búsqueda","نتائج البحث","Kết quả tìm kiếm","検索結果","ผลการค้นหา","תוצאות חיפוש"],
    select: ["选择","Select","선택","Seleccionar","اختيار","Chọn","選択","เลือก","בחירה"],
    open: ["打开","Open","열기","Abrir","فتح","Mở","開く","เปิด","פתיחה"],
    close: ["关闭","Close","닫기","Cerrar","إغلاق","Đóng","閉じる","ปิด","סגירה"]
  };

  const languageOrder = Object.keys(languages);
  let current = "zh";
  function uiText(key, vars = {}) {
    const row = strings[key];
    const label = row?.[languageOrder.indexOf(current)] ?? row?.[0] ?? key;
    return label.replace(/\{(\w+)\}/g,(token,name)=>Object.hasOwn(vars,name)?String(vars[name]):token);
  }
  function apply(root = document) {
    const attributes = {"data-i18n":"textContent","data-i18n-aria":"aria-label","data-i18n-placeholder":"placeholder","data-i18n-content":"content"};
    for (const [attribute,target] of Object.entries(attributes)) {
      for (const element of root.querySelectorAll("["+attribute+"]")) {
        const label = uiText(element.getAttribute(attribute),element.dataset);
        if (target === "textContent") element.textContent = label;
        else element.setAttribute(target, label);
      }
    }
  }
  function setLanguage(code) {
    current = Object.hasOwn(languages,code) ? code : "zh";
    document.documentElement.lang = languages[current].tag;
    document.documentElement.dir = languages[current].dir || "ltr";
    apply();
    const shortLabel = document.querySelector("[data-language-short]");
    const fullLabel = document.querySelector("[data-language-name]");
    if (shortLabel) shortLabel.textContent = languages[current].short;
    if (fullLabel) fullLabel.textContent = languages[current].name;
  }
  window.uiText = uiText;
  window.XB_I18N = {get lang() {return current;}, languages, setLanguage, apply, text:uiText};
  const route = location.pathname.split("/")[1].toLowerCase();
  setLanguage(route);
})();
