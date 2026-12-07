@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
if not exist output mkdir output
set REPO=wanzhangs/realestate

rem --- 예전 실행 파일 정리 (이 파일 하나로 통합)
for %%f in (run_screen.bat run_watch.bat run_report.bat) do if exist %%f del /q %%f
if exist aptscreen\track.py del /q aptscreen\track.py

:menu
echo.
echo ===============================================
echo   관심 단지 도구
echo ===============================================
echo   1. 전체 새로 선정 (수집 - 선정 - 원장 - 리포트, 1~3시간)
echo   2. 최근 거래 갱신 + 리포트 (5~10분)
echo   3. 리포트만 다시 만들기 (몇 초)
echo   4. GitHub 에 올리기 (data, docs)
echo   5. API 점검
echo   0. 종료
echo.
choice /c 123450 /n /m "번호를 누르세요: "
if errorlevel 6 goto end
if errorlevel 5 goto doctor
if errorlevel 4 goto push
if errorlevel 3 goto report
if errorlevel 2 goto update
if errorlevel 1 goto full

:full
echo [1/7] API 점검...
python -u -m aptscreen doctor > output\log_1_doctor.txt 2>&1
echo [2/7] 수집 대상 지역 계산...
python -u -m aptscreen regions > output\log_2_regions.txt 2>&1
echo [3/7] 실거래 수집 (새 지역만 받음, 30분~1시간)...
python -u -m aptscreen sync > output\log_3_sync.txt 2>&1
if errorlevel 2 echo   일일 호출 한도에 걸렸습니다. 내일 1번을 다시 실행하면 이어서 진행합니다. & goto menu
echo [4/7] 단지 선정 (30분~1시간)...
python -u -m aptscreen screen > output\log_4_screen.txt 2>&1
if errorlevel 1 echo   선정 단계 실패 - output\log_4_screen.txt 확인 & goto menu
echo [5/7] 관심 단지 교체 + 매매/전월세 원장 (20~40분)...
python -u -m aptscreen watch init --replace > output\log_5_watch.txt 2>&1
python -u -m aptscreen watch seed >> output\log_5_watch.txt 2>&1
echo [6/7] 건축물대장 (용적률)...
python -u -m aptscreen watch bldg > output\log_6_bldg.txt 2>&1
echo [7/7] 리포트...
python -u -m aptscreen report > output\log_7_report.txt 2>&1
if exist docs\index.html start "" "docs\index.html"
echo 완료. GitHub 에 올리려면 4번.
goto menu

:update
echo 최근 3개월 매매/전월세 갱신 중...
python -u -m aptscreen watch update > output\log_update.txt 2>&1
python -u -m aptscreen watch bldg >> output\log_update.txt 2>&1
python -u -m aptscreen report >> output\log_update.txt 2>&1
if exist docs\index.html start "" "docs\index.html"
echo 완료. 로그: output\log_update.txt
goto menu

:report
python -u -m aptscreen report > output\log_report.txt 2>&1
if exist docs\index.html start "" "docs\index.html"
echo 완료.
goto menu

:doctor
python -u -m aptscreen doctor
goto menu

:push
if "%git_token%"=="" echo   환경변수 git_token 이 없습니다. & goto menu
where git >nul 2>nul || (echo   git 을 찾지 못했습니다. & goto menu)
if not exist .git (
  git init -q -b main
  git remote add origin https://github.com/%REPO%.git
)
git config user.name >nul 2>nul || git config user.name "apt-report-pc"
git config user.email >nul 2>nul || git config user.email "apt-report-pc@users.noreply.github.com"
echo GitHub 최신 상태 가져오는 중...
git fetch -q "https://x-access-token:%git_token%@github.com/%REPO%.git" main > output\log_push.txt 2>&1 || (echo   가져오기 실패 - output\log_push.txt & goto menu)
git update-ref refs/heads/main FETCH_HEAD
git reset -q
git add -A data docs
git commit -q -m "data: PC 에서 관심 단지 데이터 갱신" >> output\log_push.txt 2>&1
git push -q "https://x-access-token:%git_token%@github.com/%REPO%.git" main:main >> output\log_push.txt 2>&1 && echo   올리기 완료: https://github.com/%REPO% || echo   올리기 실패 - output\log_push.txt
goto menu

:end
